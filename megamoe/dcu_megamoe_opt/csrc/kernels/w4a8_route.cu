#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <hip/hip_runtime.h>
#include <hip/hip_bfloat16.h>
#include <mega_moe_dcu/layout.cuh>
#include <mega_moe_dcu/common.cuh>

namespace megamoe_w4a8 {
torch::Tensor m_grouped_marlin_w4a8_gemm_nt_contiguous_hipc(
    torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor,
    torch::Tensor, torch::Tensor, int);
torch::Tensor m_grouped_marlin_w4a8_gemm_nt_contiguous_hipc_int8_g32(
    torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor,
    torch::Tensor, torch::Tensor, torch::Tensor, int);
}

namespace {
using namespace deep_gemm::mega;

struct RouteLayout {
    int ranks, experts, capacity, topk, hidden, rank;
    __device__ int64_t input_offset() const { return dcu_input_token_offset(ranks); }
    __device__ int64_t scale_offset() const { return input_offset() + int64_t(capacity) * hidden; }
    __device__ int64_t ids_offset() const { return scale_offset() + int64_t(capacity) * 4; }
    __device__ int64_t weights_offset() const { return ids_offset() + int64_t(capacity) * topk * 8; }
    __device__ int64_t combine_offset() const { return weights_offset() + int64_t(capacity) * topk * 4; }
};

template<bool Fill>
__global__ void routes_kernel(uint8_t* sym, RouteLayout p, int* counts,
                              const int* offsets, int* routes, int* indices,
                              int* inverse, float* route_weights) {
    const int task = blockIdx.x * blockDim.x + threadIdx.x;
    const int tasks_per_rank = p.capacity * p.topk;
    if (task >= p.ranks * tasks_per_rank) return;
    const int source = task / tasks_per_rank;
    const int slot = task % tasks_per_rank;
    auto* peer = dcu_peer_sym_buffer_ptrs(sym)[source];
    if (slot / p.topk >= *dcu_runtime_num_tokens_ptr(peer, p.ranks)) return;
    const int64_t expert = reinterpret_cast<const int64_t*>(peer + p.ids_offset())[slot];
    const int local_experts = p.experts / p.ranks;
    if (expert < p.rank * local_experts || expert >= (p.rank + 1) * local_experts) return;
    const int local = int(expert) - p.rank * local_experts;
    const int pos = atomicAdd(counts + local, 1);
    if constexpr (Fill) {
        const int row = offsets[local] + pos;
        routes[row] = task;
        indices[row] = local;
        if (inverse) {
            inverse[task] = row;
            route_weights[task] = reinterpret_cast<const float*>(peer + p.weights_offset())[slot];
        }
    }
}

__global__ void offsets_kernel(const int* counts, int* offsets, int experts, int alignment) {
    if (threadIdx.x == 0) {
        int sum = 0;
        for (int e = 0; e < experts; ++e) {
            offsets[e] = sum;
            sum += ((counts[e] + alignment - 1) / alignment) * alignment;
        }
        offsets[experts] = sum;
    }
}

__global__ void gather_kernel(uint8_t* sym, RouteLayout p, const int* routes,
                              int8_t* x, float* scales, int rows,
                              const int* active_rows) {
    const int end = active_rows ? *active_rows : rows;
    for (int row = blockIdx.x; row < end; row += gridDim.x) {
    const int task = routes[row];
    if (task < 0) {
        if (active_rows) continue;
        for (int c = threadIdx.x; c < p.hidden / 16; c += blockDim.x)
            reinterpret_cast<int4*>(x + int64_t(row) * p.hidden)[c] = make_int4(0, 0, 0, 0);
        if (threadIdx.x == 0) scales[row] = 1.f;
        continue;
    }
    const int source = task / (p.capacity * p.topk);
    const int token = (task % (p.capacity * p.topk)) / p.topk;
    auto* peer = dcu_peer_sym_buffer_ptrs(sym)[source];
    const auto* input = reinterpret_cast<const int4*>(peer + p.input_offset() + int64_t(token) * p.hidden);
    auto* output = reinterpret_cast<int4*>(x + int64_t(row) * p.hidden);
    for (int c = threadIdx.x; c < p.hidden / 16; c += blockDim.x) output[c] = input[c];
    if (threadIdx.x == 0) scales[row] = reinterpret_cast<const float*>(peer + p.scale_offset())[token];
    }
}

// Read each peer token once and fan it out to this rank's expert rows.
__global__ void __launch_bounds__(64) gather_tokens_kernel(uint8_t* sym, RouteLayout p, const int* inverse,
                                     int4* x, float* scales) {
    const int source = (blockIdx.x + p.rank) & 7;
    const int token = blockIdx.x >> 3;
    const int task_base = (source * p.capacity + token) * p.topk;
    int rows_reg[16];
    int nrows = 0;
    #pragma unroll 6
    for (int slot = 0; slot < p.topk; ++slot) {
        const int r = inverse[task_base + slot];
        if (r >= 0) rows_reg[nrows++] = r;
    }
    if (nrows == 0) return;
    auto* peer = dcu_peer_sym_buffer_ptrs(sym)[source];
    const int vectors_per_row = p.hidden / 16;
    const auto* input = reinterpret_cast<const int4*>(peer + p.input_offset()) +
        int64_t(token) * vectors_per_row;
    if (vectors_per_row == 256) {
        const int c0 = threadIdx.x;
        const int4 v0 = input[c0];
        const int4 v1 = input[c0 + 64];
        const int4 v2 = input[c0 + 128];
        const int4 v3 = input[c0 + 192];
        __builtin_amdgcn_sched_barrier(0);
        for (int i = 0; i < nrows; ++i) {
            int4* dst = x + int64_t(rows_reg[i]) * 256;
            dst[c0] = v0;
            dst[c0 + 64] = v1;
            dst[c0 + 128] = v2;
            dst[c0 + 192] = v3;
        }
    } else {
        for (int column = threadIdx.x; column < vectors_per_row; column += 64) {
            const int4 value = input[column];
            for (int i = 0; i < nrows; ++i) {
                x[int64_t(rows_reg[i]) * vectors_per_row + column] = value;
            }
        }
    }
    if (threadIdx.x == 0) {
        const float scale = reinterpret_cast<const float*>(peer + p.scale_offset())[token];
        for (int i = 0; i < nrows; ++i) {
            scales[rows_reg[i]] = scale;
        }
    }
}

template<bool Vectorized, bool Live = false>
__global__ void scatter_kernel(uint8_t* sym, RouteLayout p, const int* routes,
                               const hip_bfloat16* y, int rows, const int* padded_end = nullptr) {
    const int end = Live ? min(*padded_end, rows) : rows;
    const int capacity = Live ? 4096 : p.capacity;
    const int topk = Live ? 6 : p.topk;
    const int hidden = Live ? 4096 : p.hidden;
    const int64_t offset = Live ? dcu_input_token_offset(8) + int64_t(4096) * (4096 + 4 + 6 * 12)
                                : p.combine_offset();
    for (int row = blockIdx.x; row < end; row += gridDim.x) {
        const int task = routes[row];
        if (task < 0) continue;
        const int source = task / (capacity * topk);
        const int slot = task % (capacity * topk);
        auto* peer = dcu_peer_sym_buffer_ptrs(sym)[source];
        const int64_t combine_row = int64_t(slot % topk) * capacity + slot / topk;
        auto* out = reinterpret_cast<hip_bfloat16*>(peer + offset) + combine_row * hidden;
        if constexpr (Vectorized) {
            const auto* input = reinterpret_cast<const uint4*>(y + int64_t(row) * hidden);
            auto* output = reinterpret_cast<uint4*>(out);
            for (int c = threadIdx.x; c < hidden / 8; c += blockDim.x)
                output[c] = input[c];
        } else {
            for (int c = threadIdx.x; c < hidden; c += blockDim.x)
                out[c] = y[int64_t(row) * hidden + c];
        }
        if constexpr (!Live) return;
    }
}

__global__ void combine_kernel(uint8_t* sym, RouteLayout p, const int* group_map,
                               hip_bfloat16* y, int tokens) {
    asm volatile("buffer_wbinvl1_vol\n" ::: "memory");
    const int vector = blockIdx.x * blockDim.x + threadIdx.x;
    const int vectors_per_row = p.hidden / 8;
    if (vector >= tokens * vectors_per_row) return;
    const int token = vector / vectors_per_row;
    const int column = vector % vectors_per_row;
    const auto* ids = reinterpret_cast<const int64_t*>(sym + p.ids_offset()) + token * p.topk;
    const auto* weights = reinterpret_cast<const float*>(sym + p.weights_offset()) + token * p.topk;
    const auto* input = reinterpret_cast<const uint4*>(sym + p.combine_offset());
    float total[8] = {};
    // Match LightOp EP gather's FP32 FMA, BF16 rank partial, then DeepEP's
    // FP32 rank reduction. A canonical map preserves this rounding under EPLB.
    for (int owner = 0; owner < 8; ++owner) {
        float partial[8] = {};
        bool present = false;
        for (int slot = 0; slot < p.topk; ++slot) {
            const int64_t expert = ids[slot];
            if (expert < 0 || expert >= p.experts) continue;
            const int group = group_map ? group_map[expert] : int(expert) / (p.experts / p.ranks);
            if (group != owner) continue;
            present = true;
            union Pack { uint4 vector; uint16_t bits[8]; } value;
            value.vector = input[(int64_t(slot) * p.capacity + token) * vectors_per_row + column];
            const float weight = weights[slot];
            #pragma unroll
            for (int i = 0; i < 8; ++i)
                partial[i] = fmaf(bf16_bits_to_float(value.bits[i]), weight, partial[i]);
        }
        if (present) {
            #pragma unroll
            for (int i = 0; i < 8; ++i)
                total[i] += bf16_bits_to_float(float_to_bf16_bits(partial[i]));
        }
    }
    union Pack { uint4 vector; uint16_t bits[8]; } output;
    #pragma unroll
    for (int i = 0; i < 8; ++i) output.bits[i] = float_to_bf16_bits(total[i]);
    reinterpret_cast<uint4*>(y)[vector] = output.vector;
}

template<bool RankPartials = false>
__global__ void combine_topk6_kernel(uint8_t* sym, RouteLayout p, const int* group_map,
                                     hip_bfloat16* y) {
    asm volatile("buffer_wbinvl1_vol\n" ::: "memory");
    const int token = blockIdx.y;
    const int column = blockIdx.x * blockDim.x + threadIdx.x;
    const int vectors_per_row = p.hidden / 8;
    if (column >= vectors_per_row) return;
    const auto* ids = reinterpret_cast<const int64_t*>(sym + p.ids_offset()) + token * 6;
    const auto* weights = reinterpret_cast<const float*>(sym + p.weights_offset()) + token * 6;
    const auto* input = reinterpret_cast<const uint4*>(sym + p.combine_offset());
    uint64_t owner_slots = 0;
    #pragma unroll
    for (int slot = 0; slot < 6; ++slot) {
        const int64_t expert = ids[slot];
        if (expert < 0 || expert >= p.experts) continue;
        const int owner = group_map ? group_map[expert] : int(expert) / (p.experts / 8);
        if (owner >= 0 && owner < 8) owner_slots |= uint64_t(1) << (owner * 8 + slot);
    }
    float total[8] = {};
    for (int owner = 0; owner < 8; ++owner) {
        unsigned slots = unsigned(owner_slots >> (owner * 8)) & 0xffu;
        if (!slots) continue;
        if constexpr (RankPartials) {
            union Pack { uint4 vector; uint16_t bits[8]; } value;
            value.vector = input[(int64_t(owner) * p.capacity + token) * vectors_per_row + column];
            #pragma unroll
            for (int i = 0; i < 8; ++i) total[i] += bf16_bits_to_float(value.bits[i]);
            continue;
        }
        float partial[8] = {};
        do {
            const int slot = __builtin_ctz(slots);
            slots &= slots - 1;
            union Pack { uint4 vector; uint16_t bits[8]; } value;
            value.vector = input[(int64_t(slot) * p.capacity + token) * vectors_per_row + column];
            const float weight = weights[slot];
            #pragma unroll
            for (int i = 0; i < 8; ++i)
                partial[i] = fmaf(bf16_bits_to_float(value.bits[i]), weight, partial[i]);
        } while (slots);
        #pragma unroll
        for (int i = 0; i < 8; ++i)
            total[i] += bf16_bits_to_float(float_to_bf16_bits(partial[i]));
    }
    union Pack { uint4 vector; uint16_t bits[8]; } output;
    #pragma unroll
    for (int i = 0; i < 8; ++i) output.bits[i] = float_to_bf16_bits(total[i]);
    reinterpret_cast<uint4*>(y)[int64_t(token) * vectors_per_row + column] = output.vector;
}

// Each owner wrote one BF16 partial. Keep the original owner-order FP32
// reduction, including the rounding between local gather and EP reduction.
__global__ void combine_topk14_rank_partials_kernel(
    uint8_t* sym, RouteLayout p, hip_bfloat16* y) {
    asm volatile("buffer_wbinvl1_vol\n" ::: "memory");
    const int token = blockIdx.y;
    const int column = blockIdx.x * blockDim.x + threadIdx.x;
    const int vectors_per_row = p.hidden / 8;
    if (column >= vectors_per_row) return;
    const auto* ids = reinterpret_cast<const int64_t*>(sym + p.ids_offset()) +
                      token * 14;
    const auto* input = reinterpret_cast<const uint4*>(sym + p.combine_offset());
    unsigned owners = 0;
    #pragma unroll
    for (int slot = 0; slot < 14; ++slot) {
        const int64_t expert = ids[slot];
        if (expert >= 0 && expert < p.experts) {
            owners |= 1u << (int(expert) / (p.experts / 8));
        }
    }
    float total[8] = {};
    for (int owner = 0; owner < 8; ++owner) {
        if (!(owners & (1u << owner))) continue;
        union Pack { uint4 vector; uint16_t bits[8]; } value;
        value.vector = input[(int64_t(owner) * p.capacity + token) *
                             vectors_per_row + column];
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            total[i] += bf16_bits_to_float(value.bits[i]);
        }
    }
    union Pack { uint4 vector; uint16_t bits[8]; } output;
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        output.bits[i] = float_to_bf16_bits(total[i]);
    }
    reinterpret_cast<uint4*>(y)[int64_t(token) * vectors_per_row + column] =
        output.vector;
}

template<int TopK>
__global__ void scatter_rank_partials_kernel(uint8_t* sym, RouteLayout p,
                                             const int* inverse, const float* route_weights,
                                             const uint4* down) {
    asm volatile("buffer_wbinvl1_vol\n" ::: "memory");
    // Spread peer writes across destinations instead of source-major bursts.
    const int source = (blockIdx.x + p.rank) & 7;
    const int token = blockIdx.x >> 3;
    auto* peer = dcu_peer_sym_buffer_ptrs(sym)[source];
    const int task_base = (source * p.capacity + token) * TopK;
    unsigned slot_mask = 0;
    #pragma unroll
    for (int slot = 0; slot < TopK; ++slot) {
        if (inverse[task_base + slot] >= 0) slot_mask |= 1u << slot;
    }
    if (!slot_mask) return;
    const int vectors_per_row = p.hidden / 8;
    auto* output = reinterpret_cast<uint4*>(peer + p.combine_offset()) +
        (int64_t(p.rank) * p.capacity + token) * vectors_per_row;
    for (int column = threadIdx.x; column < vectors_per_row; column += blockDim.x) {
        float partial[8] = {};
        unsigned slots = slot_mask;
        do {
            const int slot = __builtin_ctz(slots);
            slots &= slots - 1;
            const int row = inverse[task_base + slot];
            union Pack { uint4 vector; uint16_t bits[8]; } value;
            value.vector = down[int64_t(row) * vectors_per_row + column];
            const float weight = route_weights[task_base + slot];
            #pragma unroll
            for (int i = 0; i < 8; ++i)
                partial[i] = fmaf(bf16_bits_to_float(value.bits[i]), weight, partial[i]);
        } while (slots);
        union Pack { uint4 vector; uint16_t bits[8]; } result;
        #pragma unroll
        for (int i = 0; i < 8; ++i) result.bits[i] = float_to_bf16_bits(partial[i]);
        output[column] = result.vector;
    }
}

RouteLayout layout(const torch::Tensor& sym, int ranks, int experts, int capacity,
                   int topk, int hidden, int rank) {
    TORCH_CHECK(sym.is_cuda() && sym.is_contiguous() && sym.element_size() == 1,
                "sym must be a contiguous device byte buffer");
    TORCH_CHECK(ranks == 8 && experts > 0 && experts % ranks == 0 &&
                experts / ranks <= 64 && capacity > 0 && capacity % 4 == 0 && topk > 0 && topk <= experts &&
                hidden > 0 && hidden % 512 == 0 && rank >= 0 && rank < ranks,
                "W4A8 requires EP8, <=64 local experts, hidden multiple of 512, capacity multiple of 4, valid topk/rank");
    const int64_t bytes = combine_token_offset(ranks, experts, capacity, topk, hidden)
        + int64_t(capacity) * topk * hidden * 2;
    TORCH_CHECK(sym.numel() >= bytes, "symmetric buffer is too small");
    TORCH_CHECK(int64_t(ranks) * capacity * topk < INT32_MAX, "route index overflow");
    return {ranks, experts, capacity, topk, hidden, rank};
}


__global__ void fused_fill_gather_meta_kernel(
        int* __restrict__ counts, int local_experts,
        int* __restrict__ routes, int* __restrict__ indices, int rows,
        int* __restrict__ inverse, int inv_numel) {
    const int tid = blockIdx.x * blockDim.x + threadIdx.x;
    const int stride = gridDim.x * blockDim.x;
    if (tid < local_experts) {
        counts[tid] = 0;
    }
    const int4 neg1 = make_int4(-1, -1, -1, -1);
    const int rows4 = rows / 4;
    auto* routes4 = reinterpret_cast<int4*>(routes);
    auto* indices4 = reinterpret_cast<int4*>(indices);
    for (int i = tid; i < rows4; i += stride) {
        routes4[i] = neg1;
        indices4[i] = neg1;
    }
    for (int i = rows4 * 4 + tid; i < rows; i += stride) {
        routes[i] = -1;
        indices[i] = -1;
    }
    if (inverse != nullptr) {
        const int inv4 = inv_numel / 4;
        auto* inverse4 = reinterpret_cast<int4*>(inverse);
        for (int i = tid; i < inv4; i += stride) {
            inverse4[i] = neg1;
        }
        for (int i = inv4 * 4 + tid; i < inv_numel; i += stride) {
            inverse[i] = -1;
        }
    }
}

void check_tensor(const torch::Tensor& t, const torch::Tensor& sym,
                  at::ScalarType dtype, const char* name) {
    TORCH_CHECK(t.device() == sym.device() && t.scalar_type() == dtype && t.is_contiguous(),
                name, " has invalid device, dtype or layout");
}

torch::Tensor count_routes(torch::Tensor sym, int ranks, int experts, int capacity,
                            int topk, int hidden, int rank, int alignment) {
    const c10::cuda::CUDAGuard guard(sym.device());
    const auto p = layout(sym, ranks, experts, capacity, topk, hidden, rank);
    TORCH_CHECK(alignment == 16 || alignment == 32 || alignment == 64 || alignment == 128 || alignment == 256, "invalid route alignment");
    auto counts = torch::zeros({experts / ranks}, sym.options().dtype(torch::kInt32));
    auto offsets = torch::empty({experts / ranks + 1}, counts.options());
    const auto stream = at::cuda::getCurrentHIPStream();
    routes_kernel<false><<<(ranks * capacity * topk + 255) / 256, 256, 0, stream>>>(
        (uint8_t*)sym.data_ptr(), p, counts.data_ptr<int>(), nullptr, nullptr, nullptr, nullptr, nullptr);
    offsets_kernel<<<1, 64, 0, stream>>>(counts.data_ptr<int>(), offsets.data_ptr<int>(), experts / ranks, alignment);
    TORCH_CHECK(hipGetLastError() == hipSuccess, "W4A8 route count launch failed");
    return offsets;
}

void gather_routes(torch::Tensor sym, torch::Tensor offsets, torch::Tensor routes,
                   torch::Tensor indices, torch::Tensor x, torch::Tensor scales,
                   int ranks, int experts, int capacity, int topk, int hidden, int rank,
                   bool device_rows, const std::optional<torch::Tensor>& inverse,
                   const std::optional<torch::Tensor>& route_weights, int launch_capacity = -1) {
    const c10::cuda::CUDAGuard guard(sym.device());
    const auto p = layout(sym, ranks, experts, capacity, topk, hidden, rank);
    for (auto t : {offsets, routes, indices}) check_tensor(t, sym, at::kInt, "route metadata");
    check_tensor(x, sym, at::kChar, "x");
    check_tensor(scales, sym, at::kFloat, "scales");
    const int rows = routes.numel();
    int* inverse_ptr = nullptr;
    float* route_weights_ptr = nullptr;
    TORCH_CHECK(inverse.has_value() == route_weights.has_value(), "inverse and route_weights must be supplied together");
    int inv_numel = 0;
    if (inverse.has_value()) {
        check_tensor(*inverse, sym, at::kInt, "inverse");
        check_tensor(*route_weights, sym, at::kFloat, "route_weights");
        TORCH_CHECK(inverse->numel() == int64_t(ranks) * capacity * topk, "inverse shape mismatch");
        TORCH_CHECK(route_weights->numel() == inverse->numel(), "route_weights shape mismatch");
        inverse_ptr = inverse->data_ptr<int>();
        route_weights_ptr = route_weights->data_ptr<float>();
        inv_numel = int(inverse->numel());
    }
    TORCH_CHECK(offsets.numel() == experts / ranks + 1 && indices.numel() == rows &&
                x.dim() == 2 && x.size(0) == rows && x.size(1) == hidden && scales.numel() == rows,
                "route gather shape mismatch");
    const int local_experts = experts / ranks;
    auto counts = torch::empty({local_experts}, offsets.options());
    const auto stream = at::cuda::getCurrentHIPStream();
    const int clear_work = std::max(local_experts, std::max((rows + 3) / 4, (inv_numel + 3) / 4));
    const int clear_blocks = std::min(512, std::max(1, (clear_work + 255) / 256));
    fused_fill_gather_meta_kernel<<<clear_blocks, 256, 0, stream>>>(
        counts.data_ptr<int>(), local_experts,
        routes.data_ptr<int>(), indices.data_ptr<int>(), rows,
        inverse_ptr, inv_numel);
    routes_kernel<true><<<(ranks * capacity * topk + 255) / 256, 256, 0, stream>>>(
        (uint8_t*)sym.data_ptr(), p, counts.data_ptr<int>(), offsets.data_ptr<int>(),
        routes.data_ptr<int>(), indices.data_ptr<int>(), inverse_ptr, route_weights_ptr);
    if (launch_capacity == -1) launch_capacity = capacity;
    TORCH_CHECK(launch_capacity > 0 && launch_capacity <= capacity);
    if (rows && device_rows && inverse_ptr && topk <= 32) {
        gather_tokens_kernel<<<ranks * launch_capacity, 64, 0, stream>>>(
            (uint8_t*)sym.data_ptr(), p, inverse_ptr,
            reinterpret_cast<int4*>(x.data_ptr<int8_t>()), scales.data_ptr<float>());
    } else if (rows) {
        gather_kernel<<<std::min(rows, 4096), 256, 0, stream>>>((uint8_t*)sym.data_ptr(), p,
            routes.data_ptr<int>(), x.data_ptr<int8_t>(), scales.data_ptr<float>(), rows,
            device_rows ? offsets.data_ptr<int>() + experts / ranks : nullptr);
    }
    TORCH_CHECK(hipGetLastError() == hipSuccess, "W4A8 route gather launch failed");
}

__global__ void __launch_bounds__(256) stage_routes_topk6_kernel(
        uint8_t* sym, RouteLayout p, int* __restrict__ counts,
        int* __restrict__ staged, int* __restrict__ inverse,
        float* __restrict__ route_weights, int launch_capacity) {
    const int idx = int(blockIdx.x) * 256 + int(threadIdx.x);
    const int tasks_per_peer = launch_capacity * 6;
    if (idx >= 8 * tasks_per_peer) return;
    const int source = idx / tasks_per_peer;
    const int slot = idx - source * tasks_per_peer;
    const int task = (source * p.capacity) * 6 + slot;
    auto* peer = dcu_peer_sym_buffer_ptrs(sym)[source];
    if ((slot / 6) >= *dcu_runtime_num_tokens_ptr(peer, 8)) {
        staged[task] = -1;
        inverse[task] = -1;
        return;
    }
    const int64_t expert = reinterpret_cast<const int64_t*>(peer + p.ids_offset())[slot];
    const int local_experts = p.experts / 8;
    const int base_expert = p.rank * local_experts;
    if (expert < base_expert || expert >= base_expert + local_experts) {
        staged[task] = -1;
        inverse[task] = -1;
        return;
    }
    const int local = int(expert) - base_expert;
    route_weights[task] = reinterpret_cast<const float*>(peer + p.weights_offset())[slot];
    const int pos = atomicAdd(counts + local, 1);
    staged[task] = (pos << 6) | local;
}

__global__ void __launch_bounds__(64) wave64_offsets_and_reset_kernel(
        int* __restrict__ counts, int* __restrict__ offsets,
        int local_experts, int alignment) {
    const int tid = int(threadIdx.x);
    int c = 0;
    if (tid < local_experts) {
        c = counts[tid];
        counts[tid] = 0;
    }
    const int padded = (c + alignment - 1) & ~(alignment - 1);
    int prefix = padded;
    #pragma unroll
    for (int d = 1; d < 64; d <<= 1) {
        const int n = __shfl_up(prefix, d, 64);
        if (tid >= d) prefix += n;
    }
    if (tid < local_experts) {
        offsets[tid] = prefix - padded;
    }
    if (tid == local_experts - 1) {
        offsets[local_experts] = prefix;
    }
}

__global__ void __launch_bounds__(64) gather_tokens_resolved_h4096_topk6_kernel(
        uint8_t* sym, RouteLayout p,
        const int* __restrict__ offsets,
        const int* __restrict__ staged,
        int* __restrict__ inverse,
        int4* __restrict__ x,
        float* __restrict__ scales,
        int total_tokens) {
    const int c0 = int(threadIdx.x);
    for (int blk = int(blockIdx.x); blk < total_tokens; blk += int(gridDim.x)) {
        const int source = (blk + p.rank) & 7;
        const int token = blk >> 3;
        const int task_base = (source * p.capacity + token) * 6;
        int rows_reg[6];
        int nrows = 0;
        #pragma unroll
        for (int slot = 0; slot < 6; ++slot) {
            const int tagged = staged[task_base + slot];
            if (tagged >= 0) {
                const int row = offsets[tagged & 63] + (tagged >> 6);
                rows_reg[nrows++] = row;
                if (c0 == 0) inverse[task_base + slot] = row;
            }
        }
        if (nrows == 0) continue;
        auto* peer = dcu_peer_sym_buffer_ptrs(sym)[source];
        const auto* input = reinterpret_cast<const int4*>(peer + p.input_offset()) + int64_t(token) * 256;
        const int4 v0 = input[c0];
        const int4 v1 = input[c0 + 64];
        const int4 v2 = input[c0 + 128];
        const int4 v3 = input[c0 + 192];
        const float sc = (c0 == 0) ? reinterpret_cast<const float*>(peer + p.scale_offset())[token] : 0.0f;
        __builtin_amdgcn_sched_barrier(0);
        for (int i = 0; i < nrows; ++i) {
            int4* dst = x + int64_t(rows_reg[i]) * 256;
            dst[c0] = v0;
            dst[c0 + 64] = v1;
            dst[c0 + 128] = v2;
            dst[c0 + 192] = v3;
            if (c0 == 0) scales[rows_reg[i]] = sc;
        }
    }
}
void prepare_and_gather_routes(
        torch::Tensor sym, torch::Tensor counts, torch::Tensor offsets,
        torch::Tensor staged, torch::Tensor inverse, torch::Tensor route_weights,
        torch::Tensor x, torch::Tensor scales,
        int ranks, int experts, int capacity, int topk, int hidden, int rank,
        int alignment, int launch_capacity, int max_blocks = 0) {
    const c10::cuda::CUDAGuard guard(sym.device());
    const auto p = layout(sym, ranks, experts, capacity, topk, hidden, rank);
    TORCH_CHECK(ranks == 8 && topk == 6 && hidden == 4096 && experts / ranks <= 64,
                "prepare_and_gather_routes requires EP8, topk=6, hidden=4096, <=64 local experts");
    TORCH_CHECK(alignment == 16 || alignment == 32 || alignment == 64 || alignment == 128 || alignment == 256,
                "invalid route alignment");
    check_tensor(counts, sym, at::kInt, "counts");
    check_tensor(offsets, sym, at::kInt, "offsets");
    check_tensor(staged, sym, at::kInt, "staged");
    check_tensor(inverse, sym, at::kInt, "inverse");
    check_tensor(route_weights, sym, at::kFloat, "route_weights");
    check_tensor(x, sym, at::kChar, "x");
    check_tensor(scales, sym, at::kFloat, "scales");
    const int local_experts = experts / ranks;
    const int64_t inv_need = int64_t(ranks) * capacity * topk;
    TORCH_CHECK(counts.numel() == local_experts && offsets.numel() == local_experts + 1,
                "counts/offsets shape mismatch");
    TORCH_CHECK(staged.numel() >= inv_need && inverse.numel() == inv_need &&
                route_weights.numel() == inv_need,
                "staged/inverse/route_weights shape mismatch");
    TORCH_CHECK(x.dim() == 2 && x.size(1) == hidden && scales.numel() == x.size(0),
                "x/scales shape mismatch");
    if (launch_capacity == -1) launch_capacity = capacity;
    TORCH_CHECK(launch_capacity > 0 && launch_capacity <= capacity, "invalid launch_capacity");
    const auto stream = at::cuda::getCurrentHIPStream();
    const int total_slots = 8 * launch_capacity * 6;
    stage_routes_topk6_kernel<<<(total_slots + 255) / 256, 256, 0, stream>>>(
        (uint8_t*)sym.data_ptr(), p, counts.data_ptr<int>(),
        staged.data_ptr<int>(), inverse.data_ptr<int>(),
        route_weights.data_ptr<float>(), launch_capacity);
    wave64_offsets_and_reset_kernel<<<1, 64, 0, stream>>>(
        counts.data_ptr<int>(), offsets.data_ptr<int>(), local_experts, alignment);
    const int total_tokens = 8 * launch_capacity;
    int grid = total_tokens;
    if (max_blocks > 0 && max_blocks < grid) grid = max_blocks;
    if (x.size(0) > 0 && grid > 0) {
        gather_tokens_resolved_h4096_topk6_kernel<<<grid, 64, 0, stream>>>(
            (uint8_t*)sym.data_ptr(), p, offsets.data_ptr<int>(),
            staged.data_ptr<int>(), inverse.data_ptr<int>(),
            reinterpret_cast<int4*>(x.data_ptr<int8_t>()),
            scales.data_ptr<float>(), total_tokens);
    }
    TORCH_CHECK(hipGetLastError() == hipSuccess, "W4A8 prepare_and_gather_routes launch failed");
}
void scatter_routes(torch::Tensor sym, torch::Tensor routes, torch::Tensor y,
                    int ranks, int experts, int capacity, int topk, int hidden, int rank,
                    bool vectorized, const std::optional<torch::Tensor>& padded_end) {
    const c10::cuda::CUDAGuard guard(sym.device());
    const auto p = layout(sym, ranks, experts, capacity, topk, hidden, rank);
    check_tensor(routes, sym, at::kInt, "routes");
    check_tensor(y, sym, at::kBFloat16, "y");
    TORCH_CHECK(y.dim() == 2 && y.size(0) == routes.numel() && y.size(1) == hidden,
                "route scatter shape mismatch");
    if (padded_end) {
        check_tensor(*padded_end, sym, at::kInt, "padded_end");
        TORCH_CHECK(padded_end->numel() == 1 && vectorized && ranks == 8 && experts == 512 &&
                    capacity == 4096 && topk == 6 && hidden == 4096 &&
                    reinterpret_cast<uintptr_t>(y.data_ptr()) % alignof(uint4) == 0,
                    "unsupported live-row scatter layout");
        if (routes.numel())
            scatter_kernel<true, true><<<320, 256, 0, at::cuda::getCurrentHIPStream()>>>(
                (uint8_t*)sym.data_ptr(), p, routes.data_ptr<int>(), (hip_bfloat16*)y.data_ptr(),
                routes.numel(), padded_end->data_ptr<int>());
        TORCH_CHECK(hipGetLastError() == hipSuccess, "W4A8 live-row scatter launch failed");
        return;
    }
    if (routes.numel()) {
        if (vectorized) {
            scatter_kernel<true><<<routes.numel(), 256, 0, at::cuda::getCurrentHIPStream()>>>(
                (uint8_t*)sym.data_ptr(), p, routes.data_ptr<int>(), (hip_bfloat16*)y.data_ptr(), routes.numel());
        } else {
            scatter_kernel<false><<<routes.numel(), 256, 0, at::cuda::getCurrentHIPStream()>>>(
                (uint8_t*)sym.data_ptr(), p, routes.data_ptr<int>(), (hip_bfloat16*)y.data_ptr(), routes.numel());
        }
    }
    TORCH_CHECK(hipGetLastError() == hipSuccess, "W4A8 route scatter launch failed");
}

void combine_routes(torch::Tensor sym, const std::optional<torch::Tensor>& group_map,
                    torch::Tensor y, int ranks, int experts, int capacity,
                    int topk, int hidden, int rank, bool compact, bool rank_partials) {
    const c10::cuda::CUDAGuard guard(sym.device());
    const auto p = layout(sym, ranks, experts, capacity, topk, hidden, rank);
    check_tensor(y, sym, at::kBFloat16, "y");
    TORCH_CHECK(y.dim() == 2 && y.size(0) <= capacity && y.size(1) == hidden, "combine output shape mismatch");
    const int* groups = nullptr;
    if (group_map.has_value()) {
        check_tensor(*group_map, sym, at::kInt, "group_map");
        TORCH_CHECK(group_map->dim() == 1 && group_map->numel() == experts, "group_map must have one entry per physical expert");
        groups = group_map->data_ptr<int>();
    }
    const int vectors = y.size(0) * hidden / 8;
    if (rank_partials) {
        TORCH_CHECK((topk == 6 || topk == 14) && !group_map.has_value(),
                    "rank partials require topk6/14 and canonical physical groups");
        TORCH_CHECK(sym.numel() >= combine_token_offset(ranks, experts, capacity, topk, hidden) +
                    int64_t(ranks) * capacity * hidden * 2, "rank partial buffer is too small");
    }
    if (vectors) {
        if (rank_partials) {
            const dim3 grid((hidden / 8 + 127) / 128, y.size(0));
            if (topk == 14) {
                combine_topk14_rank_partials_kernel<<<grid, 128, 0, at::cuda::getCurrentHIPStream()>>>(
                    (uint8_t*)sym.data_ptr(), p, (hip_bfloat16*)y.data_ptr());
            } else {
                combine_topk6_kernel<true><<<grid, 128, 0, at::cuda::getCurrentHIPStream()>>>(
                    (uint8_t*)sym.data_ptr(), p, nullptr, (hip_bfloat16*)y.data_ptr());
            }
        } else if (compact && topk == 6) {
            const dim3 grid((hidden / 8 + 127) / 128, y.size(0));
            combine_topk6_kernel<false><<<grid, 128, 0, at::cuda::getCurrentHIPStream()>>>(
                (uint8_t*)sym.data_ptr(), p, groups, (hip_bfloat16*)y.data_ptr());
        } else {
            combine_kernel<<<(vectors + 255) / 256, 256, 0, at::cuda::getCurrentHIPStream()>>>(
                (uint8_t*)sym.data_ptr(), p, groups, (hip_bfloat16*)y.data_ptr(), y.size(0));
        }
    }
    TORCH_CHECK(hipGetLastError() == hipSuccess, "W4A8 combine launch failed");
}

void scatter_rank_partials(torch::Tensor sym, torch::Tensor inverse,
                           torch::Tensor route_weights, torch::Tensor down,
                           int ranks, int experts, int capacity, int topk, int hidden, int rank, int launch_capacity = -1) {
    const c10::cuda::CUDAGuard guard(sym.device());
    const auto p = layout(sym, ranks, experts, capacity, topk, hidden, rank);
    check_tensor(inverse, sym, at::kInt, "inverse");
    check_tensor(route_weights, sym, at::kFloat, "route_weights");
    check_tensor(down, sym, at::kBFloat16, "down");
    TORCH_CHECK((topk == 6 || topk == 14) && inverse.numel() == int64_t(ranks) * capacity * topk &&
                route_weights.numel() == inverse.numel() &&
                down.dim() == 2 && down.size(1) == hidden, "invalid rank-partial shape");
    TORCH_CHECK(sym.numel() >= combine_token_offset(ranks, experts, capacity, topk, hidden) +
                int64_t(ranks) * capacity * hidden * 2, "rank partial buffer is too small");
    if (launch_capacity == -1) launch_capacity = capacity;
    TORCH_CHECK(launch_capacity > 0 && launch_capacity <= capacity);
    if (topk == 14) {
        scatter_rank_partials_kernel<14><<<ranks * launch_capacity, 256, 0, at::cuda::getCurrentHIPStream()>>>(
            (uint8_t*)sym.data_ptr(), p, inverse.data_ptr<int>(), route_weights.data_ptr<float>(),
            (const uint4*)down.data_ptr());
    } else {
        scatter_rank_partials_kernel<6><<<ranks * launch_capacity, 256, 0, at::cuda::getCurrentHIPStream()>>>(
            (uint8_t*)sym.data_ptr(), p, inverse.data_ptr<int>(), route_weights.data_ptr<float>(),
            (const uint4*)down.data_ptr());
    }
    TORCH_CHECK(hipGetLastError() == hipSuccess, "W4A8 rank-partial scatter launch failed");
}


template<int TopK>
__global__ void __launch_bounds__(256) send_int8_partials_kernel(
        uint8_t* sym, RouteLayout p,
        const int* __restrict__ inverse,
        const float* __restrict__ route_weights,
        const uint4* __restrict__ down,
        int total_tasks) {
    __shared__ float s_scales[64];
    const int tid = int(threadIdx.x);
    const int vectors_per_row = p.hidden / 8;
    const int num_blocks256 = p.hidden / 256;

    for (int blk = int(blockIdx.x); blk < total_tasks; blk += int(gridDim.x)) {
        const int source = (blk + p.rank) & 7;
        const int token = blk >> 3;
        const int task_base = (source * p.capacity + token) * TopK;
        unsigned slot_mask = 0;
        #pragma unroll
        for (int slot = 0; slot < TopK; ++slot) {
            if (inverse[task_base + slot] >= 0) slot_mask |= 1u << slot;
        }
        if (!slot_mask) continue;

        auto* peer = dcu_peer_sym_buffer_ptrs(sym)[source];
        const int64_t dst_slot = int64_t(p.rank) * p.capacity + token;
        auto* dst_q = reinterpret_cast<uint2*>(peer + p.combine_offset()) + dst_slot * vectors_per_row;
        auto* dst_s = reinterpret_cast<float*>(
            peer + p.combine_offset() + int64_t(p.ranks) * p.capacity * p.hidden) + dst_slot * num_blocks256;

        for (int col8 = tid; col8 < vectors_per_row; col8 += 256) {
            float partial[8] = {};
            unsigned slots = slot_mask;
            do {
                const int slot = __builtin_ctz(slots);
                slots &= slots - 1;
                const int row = inverse[task_base + slot];
                union Pack { uint4 vector; uint16_t bits[8]; } value;
                value.vector = down[int64_t(row) * vectors_per_row + col8];
                const float weight = route_weights[task_base + slot];
                #pragma unroll
                for (int i = 0; i < 8; ++i)
                    partial[i] = fmaf(bf16_bits_to_float(value.bits[i]), weight, partial[i]);
            } while (slots);

            float amax = 0.0f;
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                partial[i] = bf16_bits_to_float(float_to_bf16_bits(partial[i]));
                amax = fmaxf(amax, fabsf(partial[i]));
            }
            // 32 consecutive threads cover 32 * 8 = 256 columns exactly.
            #pragma unroll
            for (int sh = 16; sh >= 1; sh >>= 1) {
                amax = fmaxf(amax, __shfl_xor(amax, sh, 32));
            }
            const float scale = amax * (1.0f / 127.0f);
            const float inv_scale = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
            union QPack { uint2 u2; int8_t c[8]; } qv;
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                int qi = __float2int_rn(partial[i] * inv_scale);
                qi = max(-127, min(127, qi));
                qv.c[i] = static_cast<int8_t>(qi);
            }
            dst_q[col8] = qv.u2;
            if ((tid & 31) == 0) {
                const int b256 = col8 >> 5;
                if (b256 < 64) s_scales[b256] = scale;
                else dst_s[b256] = scale;
            }
        }
        __syncthreads();
        if (num_blocks256 <= 64 && (num_blocks256 & 3) == 0) {
            const int vec4s = num_blocks256 >> 2;
            if (tid < vec4s) {
                reinterpret_cast<float4*>(dst_s)[tid] = reinterpret_cast<const float4*>(s_scales)[tid];
            }
        } else if (tid < min(num_blocks256, 64)) {
            dst_s[tid] = s_scales[tid];
        }
        __syncthreads();
    }
}

template<int TopK>
__global__ void __launch_bounds__(256) receive_int8_partials_kernel(
        const uint8_t* __restrict__ sym, RouteLayout p,
        const uint4* __restrict__ shared_out,
        float routed_scale,
        uint4* __restrict__ y) {
    asm volatile("buffer_wbinvl1_vol\n" ::: "memory");
    const int token = int(blockIdx.x);
    const int tid = int(threadIdx.x);
    const int local_experts = p.experts / 8;
    const auto* ids = reinterpret_cast<const int64_t*>(sym + p.ids_offset()) + int64_t(token) * TopK;
    unsigned owner_mask = 0;
    #pragma unroll
    for (int slot = 0; slot < TopK; ++slot) {
        const int64_t expert = ids[slot];
        if (expert >= 0 && expert < p.experts) {
            const int owner = int(expert) / local_experts;
            owner_mask |= (1u << owner);
        }
    }

    const int vec16_per_row = p.hidden / 16;
    const int num_blocks256 = p.hidden / 256;
    const auto* local_q = reinterpret_cast<const int4*>(sym + p.combine_offset());
    const auto* local_s = reinterpret_cast<const float*>(
        sym + p.combine_offset() + int64_t(p.ranks) * p.capacity * p.hidden);

    for (int c16 = tid; c16 < vec16_per_row; c16 += 256) {
        float total[16] = {};
        const int b256 = c16 >> 4;
        unsigned owners = owner_mask;
        while (owners) {
            const int owner = __builtin_ctz(owners);
            owners &= owners - 1;
            const int64_t slot_idx = int64_t(owner) * p.capacity + token;
            union Q16 { int4 v; int8_t c[16]; } qv;
            qv.v = local_q[slot_idx * vec16_per_row + c16];
            const float sc = local_s[slot_idx * num_blocks256 + b256];
            #pragma unroll
            for (int i = 0; i < 16; ++i) {
                total[i] = fmaf(static_cast<float>(qv.c[i]), sc, total[i]);
            }
        }
        const int64_t out_vec8 = int64_t(token) * (vec16_per_row * 2) + int64_t(c16) * 2;
        if (shared_out != nullptr) {
            union Pack { uint4 vector; uint16_t bits[8]; } sh0, sh1;
            sh0.vector = shared_out[out_vec8];
            sh1.vector = shared_out[out_vec8 + 1];
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                total[i] = fmaf(total[i], routed_scale, bf16_bits_to_float(sh0.bits[i]));
                total[i + 8] = fmaf(total[i + 8], routed_scale, bf16_bits_to_float(sh1.bits[i]));
            }
        } else if (routed_scale != 1.0f) {
            #pragma unroll
            for (int i = 0; i < 16; ++i) total[i] *= routed_scale;
        }
        union Pack { uint4 vector; uint16_t bits[8]; } out0, out1;
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            out0.bits[i] = float_to_bf16_bits(total[i]);
            out1.bits[i] = float_to_bf16_bits(total[i + 8]);
        }
        y[out_vec8] = out0.vector;
        y[out_vec8 + 1] = out1.vector;
    }
}

__global__ void __launch_bounds__(256) send_int8_partials_h4096_topk6_kernel(
        uint8_t* sym, RouteLayout p,
        const int* __restrict__ inverse,
        const float* __restrict__ route_weights,
        const uint4* __restrict__ down,
        int total_tasks) {
    const int tid = int(threadIdx.x);
    for (int blk = int(blockIdx.x); blk < total_tasks; blk += int(gridDim.x)) {
        const int source = (blk + p.rank) & 7;
        const int token = blk >> 3;
        const int task_base = (source * p.capacity + token) * 6;
        unsigned slot_mask = 0u;
        #pragma unroll
        for (int slot = 0; slot < 6; ++slot) {
            if (inverse[task_base + slot] >= 0) slot_mask |= (1u << slot);
        }
        if (!slot_mask) continue;

        auto* peer = dcu_peer_sym_buffer_ptrs(sym)[source];
        const int64_t dst_slot = int64_t(p.rank) * p.capacity + token;
        auto* dst_q = reinterpret_cast<uint2*>(peer + p.combine_offset()) + dst_slot * 512;
        auto* dst_s = reinterpret_cast<float*>(
            peer + p.combine_offset() + int64_t(p.ranks) * p.capacity * 4096) + dst_slot * 16;

        #pragma unroll
        for (int pass = 0; pass < 2; ++pass) {
            const int col8 = tid + pass * 256;
            float partial[8] = {};
            unsigned slots = slot_mask;
            do {
                const int slot = __builtin_ctz(slots);
                slots &= slots - 1;
                const int row = inverse[task_base + slot];
                union Pack { uint4 vector; uint16_t bits[8]; } value;
                value.vector = down[int64_t(row) * 512 + col8];
                const float weight = route_weights[task_base + slot];
                #pragma unroll
                for (int i = 0; i < 8; ++i)
                    partial[i] = fmaf(bf16_bits_to_float(value.bits[i]), weight, partial[i]);
            } while (slots);

            float amax = 0.0f;
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                partial[i] = bf16_bits_to_float(float_to_bf16_bits(partial[i]));
                amax = fmaxf(amax, fabsf(partial[i]));
            }
            #pragma unroll
            for (int sh = 16; sh >= 1; sh >>= 1) {
                amax = fmaxf(amax, __shfl_xor(amax, sh, 32));
            }
            const float scale = amax * (1.0f / 127.0f);
            const float inv_scale = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
            union QPack { uint2 u2; int8_t c[8]; } qv;
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                int qi = __float2int_rn(partial[i] * inv_scale);
                qi = max(-127, min(127, qi));
                qv.c[i] = static_cast<int8_t>(qi);
            }
            dst_q[col8] = qv.u2;
            if ((tid & 31) == 0) {
                dst_s[col8 >> 5] = scale;
            }
        }
    }
}
void send_int8_partials(torch::Tensor sym, torch::Tensor inverse,
                        torch::Tensor route_weights, torch::Tensor down,
                        int ranks, int experts, int capacity, int topk, int hidden, int rank,
                        int launch_capacity = -1, int max_blocks = 0) {
    const c10::cuda::CUDAGuard guard(sym.device());
    const auto p = layout(sym, ranks, experts, capacity, topk, hidden, rank);
    check_tensor(inverse, sym, at::kInt, "inverse");
    check_tensor(route_weights, sym, at::kFloat, "route_weights");
    check_tensor(down, sym, at::kBFloat16, "down");
    TORCH_CHECK(topk == 6 && hidden % 256 == 0 &&
                inverse.numel() == int64_t(ranks) * capacity * topk &&
                route_weights.numel() == inverse.numel() &&
                down.dim() == 2 && down.size(1) == hidden, "invalid int8-partial send shape");
    const int64_t need = combine_token_offset(ranks, experts, capacity, topk, hidden) +
                         int64_t(ranks) * capacity * (int64_t(hidden) + int64_t(hidden / 256) * 4);
    TORCH_CHECK(sym.numel() >= need, "symm buffer too small for int8 partials");
    if (launch_capacity == -1) launch_capacity = capacity;
    TORCH_CHECK(launch_capacity > 0 && launch_capacity <= capacity);
    const int total_tasks = ranks * launch_capacity;
    int grid = total_tasks;
    if (max_blocks > 0 && max_blocks < grid) grid = max_blocks;
    if (hidden == 4096) {
        send_int8_partials_h4096_topk6_kernel<<<grid, 256, 0, at::cuda::getCurrentHIPStream()>>>(
            (uint8_t*)sym.data_ptr(), p, inverse.data_ptr<int>(), route_weights.data_ptr<float>(),
            (const uint4*)down.data_ptr(), total_tasks);
    } else {
        send_int8_partials_kernel<6><<<grid, 256, 0, at::cuda::getCurrentHIPStream()>>>(
            (uint8_t*)sym.data_ptr(), p, inverse.data_ptr<int>(), route_weights.data_ptr<float>(),
            (const uint4*)down.data_ptr(), total_tasks);
    }
    TORCH_CHECK(hipGetLastError() == hipSuccess, "W4A8 send_int8_partials launch failed");
}

void receive_int8_partials(torch::Tensor sym, torch::Tensor y,
                           const std::optional<torch::Tensor>& shared_out,
                           float routed_scale,
                           int ranks, int experts, int capacity, int topk, int hidden, int rank) {
    const c10::cuda::CUDAGuard guard(sym.device());
    const auto p = layout(sym, ranks, experts, capacity, topk, hidden, rank);
    check_tensor(y, sym, at::kBFloat16, "y");
    TORCH_CHECK(topk == 6 && hidden % 256 == 0 &&
                y.dim() == 2 && y.size(0) <= capacity && y.size(1) == hidden,
                "invalid int8-partial receive shape");
    const uint4* shared_ptr = nullptr;
    if (shared_out.has_value()) {
        check_tensor(*shared_out, sym, at::kBFloat16, "shared_out");
        TORCH_CHECK(shared_out->sizes() == y.sizes(), "shared_out shape mismatch");
        shared_ptr = reinterpret_cast<const uint4*>(shared_out->data_ptr());
    }
    if (y.size(0) > 0) {
        receive_int8_partials_kernel<6><<<int(y.size(0)), 256, 0, at::cuda::getCurrentHIPStream()>>>(
            (const uint8_t*)sym.data_ptr(), p, shared_ptr, routed_scale,
            reinterpret_cast<uint4*>(y.data_ptr()));
        TORCH_CHECK(hipGetLastError() == hipSuccess, "W4A8 receive_int8_partials launch failed");
    }
}

constexpr int PullCap = 4096;
constexpr int PullH = 4096;
constexpr int PullVecH = PullH / 8;
constexpr int PullTop = 6;
constexpr int PullInv = 8 * PullCap * PullTop;

template<int ColSplits, int Threads>
__global__ void __launch_bounds__(Threads) pull_combine_v5_kernel(
        const uint64_t* __restrict__ ptrs,
        const uint8_t* __restrict__ sym,
        const int* __restrict__ group_map,
        const uint4* __restrict__ shared_out,
        float routed_scale,
        uint4* __restrict__ out,
        int tokens,
        int rank) {
    asm volatile("buffer_wbinvl1_vol\n" ::: "memory");
    const int col_group = (ColSplits == 1) ? 0 : int(blockIdx.x);
    const int token = (ColSplits == 1) ? int(blockIdx.x) : int(blockIdx.y);
    if (token >= tokens) return;

    __shared__ const uint4* s_src[PullTop];
    __shared__ float s_weight[PullTop];
    __shared__ unsigned s_owner_slots[8];
    __shared__ unsigned s_valid_mask;

    if (threadIdx.x < 8) {
        s_owner_slots[threadIdx.x] = 0u;
        if (threadIdx.x == 0) s_valid_mask = 0u;
    }
    __syncthreads();

    if (threadIdx.x < PullTop) {
        const int slot = threadIdx.x;
        const auto* ids = reinterpret_cast<const int64_t*>(
            sym + dcu_input_token_offset(8) + int64_t(PullCap) * (PullH + 4)) + token * PullTop;
        const auto* weights = reinterpret_cast<const float*>(
            sym + dcu_input_token_offset(8) + int64_t(PullCap) * (PullH + 4 + PullTop * 8)) + token * PullTop;

        const int expert = int(ids[slot]);
        const uint4* src_ptr = nullptr;
        float w = 0.0f;
        if (expert >= 0 && expert < 512) {
            const int peer = expert / 64;
            const int* inverse = reinterpret_cast<const int*>(ptrs[8 + peer]);
            const int row = inverse[(rank * PullCap + token) * PullTop + slot];
            if (row >= 0) {
                w = weights[slot];
                src_ptr = reinterpret_cast<const uint4*>(ptrs[peer]) + int64_t(row) * PullVecH;
                const int owner = group_map ? group_map[expert] : peer;
                if (owner >= 0 && owner < 8) {
                    atomicOr(&s_owner_slots[owner], 1u << slot);
                    atomicOr(&s_valid_mask, 1u << slot);
                }
            }
        }
        s_src[slot] = src_ptr;
        s_weight[slot] = w;
    }
    __syncthreads();

    const unsigned valid_slots = s_valid_mask;
    float w_reg[PullTop];
    const uint4* src_reg[PullTop];
    #pragma unroll
    for (int slot = 0; slot < PullTop; ++slot) {
        w_reg[slot] = s_weight[slot];
        src_reg[slot] = s_src[slot];
    }
    unsigned owner_mask[8];
    #pragma unroll
    for (int owner = 0; owner < 8; ++owner) {
        owner_mask[owner] = s_owner_slots[owner];
    }

    constexpr int ColsPerBlock = PullVecH / ColSplits;
    constexpr int ColsPerThread = ColsPerBlock / Threads;
    const int col_base = col_group * ColsPerBlock;
    union Value { uint4 v; unsigned short bits[8]; };

    #pragma unroll
    for (int c = 0; c < ColsPerThread; ++c) {
        const int column = col_base + c * Threads + threadIdx.x;
        Value values[PullTop];
        #pragma unroll
        for (int slot = PullTop - 1; slot >= 0; --slot) {
            if (valid_slots & (1u << slot)) {
                values[slot].v = src_reg[slot][column];
            }
        }
        Value sh_val;
        if (shared_out != nullptr) {
            sh_val.v = shared_out[int64_t(token) * PullVecH + column];
        }
        __builtin_amdgcn_sched_barrier(0);

        float total[8] = {};
        #pragma unroll
        for (int owner = 0; owner < 8; ++owner) {
            const unsigned slots = owner_mask[owner];
            if (!slots) continue;
            float partial[8] = {};
            #pragma unroll
            for (int slot = 0; slot < PullTop; ++slot) {
                if (!(slots & (1u << slot))) continue;
                #pragma unroll
                for (int i = 0; i < 8; ++i) {
                    partial[i] = fmaf(bf16_bits_to_float(values[slot].bits[i]), w_reg[slot], partial[i]);
                }
            }
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                total[i] += bf16_bits_to_float(float_to_bf16_bits(partial[i]));
            }
        }

        Value result;
        if (shared_out != nullptr) {
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                float routed_bf16 = bf16_bits_to_float(float_to_bf16_bits(total[i]));
                float s_bf16 = bf16_bits_to_float(sh_val.bits[i]);
                result.bits[i] = float_to_bf16_bits(s_bf16 + routed_scale * routed_bf16);
            }
        } else if (routed_scale != 1.0f) {
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                float routed_bf16 = bf16_bits_to_float(float_to_bf16_bits(total[i]));
                result.bits[i] = float_to_bf16_bits(routed_scale * routed_bf16);
            }
        } else {
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                result.bits[i] = float_to_bf16_bits(total[i]);
            }
        }
        out[int64_t(token) * PullVecH + column] = result.v;
    }
}

__global__ void refresh_peer_inputs_kernel(
        uint4* destination, int4* inverse_destination,
        const uint4* source, const int4* inverse_source, const int* active) {
    const int64_t thread = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (destination != source) {
        for (int64_t i = thread; i < int64_t(*active) * PullVecH; i += int64_t(gridDim.x) * blockDim.x) {
            destination[i] = source[i];
        }
    }
    if (inverse_destination != inverse_source) {
        for (int i = int(thread); i < PullInv / 4; i += gridDim.x * blockDim.x) {
            inverse_destination[i] = inverse_source[i];
        }
    }
}

void pull_combine(torch::Tensor peer_ptrs, torch::Tensor sym,
                  const std::optional<torch::Tensor>& group_map,
                  const std::optional<torch::Tensor>& shared_out,
                  float routed_scale, torch::Tensor out, int rank, int geometry = 0) {
    const c10::cuda::CUDAGuard guard(sym.device());
    TORCH_CHECK(rank >= 0 && rank < 8, "invalid EP8 rank for pull_combine");
    check_tensor(peer_ptrs, sym, at::kLong, "peer_ptrs");
    check_tensor(out, sym, at::kBFloat16, "out");
    TORCH_CHECK(peer_ptrs.numel() == 16, "peer_ptrs must hold 16 int64 pointers");
    TORCH_CHECK(out.dim() == 2 && out.size(1) == PullH && out.size(0) > 0 && out.size(0) <= PullCap,
                "invalid pull_combine output shape");
    const int tokens = int(out.size(0));
    const int* groups = nullptr;
    if (group_map.has_value()) {
        check_tensor(*group_map, sym, at::kInt, "group_map");
        TORCH_CHECK(group_map->numel() == 512, "group_map must have 512 entries");
        groups = group_map->data_ptr<int>();
    }
    const uint4* sh_ptr = nullptr;
    if (shared_out.has_value()) {
        check_tensor(*shared_out, sym, at::kBFloat16, "shared_out");
        TORCH_CHECK(shared_out->sizes() == out.sizes(), "shared_out shape must match out");
        sh_ptr = reinterpret_cast<const uint4*>(shared_out->data_ptr());
    }
    int geom = (geometry == 0) ? ((tokens <= 128) ? 128 : 256) : geometry;
    auto stream = at::cuda::getCurrentHIPStream();
    const auto* p64 = reinterpret_cast<const uint64_t*>(peer_ptrs.data_ptr<int64_t>());
    const auto* sym_ptr = reinterpret_cast<const uint8_t*>(sym.data_ptr());
    auto* out_ptr = reinterpret_cast<uint4*>(out.data_ptr());
    switch (geom) {
        case 256:
            pull_combine_v5_kernel<1, 256><<<dim3(tokens), 256, 0, stream>>>(
                p64, sym_ptr, groups, sh_ptr, routed_scale, out_ptr, tokens, rank);
            break;
        case 257:
            pull_combine_v5_kernel<2, 256><<<dim3(2, tokens), 256, 0, stream>>>(
                p64, sym_ptr, groups, sh_ptr, routed_scale, out_ptr, tokens, rank);
            break;
        case 128:
            pull_combine_v5_kernel<4, 128><<<dim3(4, tokens), 128, 0, stream>>>(
                p64, sym_ptr, groups, sh_ptr, routed_scale, out_ptr, tokens, rank);
            break;
        case 64:
            pull_combine_v5_kernel<8, 64><<<dim3(8, tokens), 64, 0, stream>>>(
                p64, sym_ptr, groups, sh_ptr, routed_scale, out_ptr, tokens, rank);
            break;
        case 512:
            pull_combine_v5_kernel<1, 512><<<dim3(tokens), 512, 0, stream>>>(
                p64, sym_ptr, groups, sh_ptr, routed_scale, out_ptr, tokens, rank);
            break;
        default:
            TORCH_CHECK(false, "unsupported pull_combine geometry");
    }
    TORCH_CHECK(hipGetLastError() == hipSuccess, "W4A8 pull_combine launch failed");
}


constexpr int PullVecI8 = PullH / 16;  // 256 uint4 of int8

__device__ __forceinline__ float pull_wave64_max(float v) {
    for (int offset = 32; offset > 0; offset >>= 1) {
        v = fmaxf(v, __shfl_xor(v, offset, 64));
    }
    return v;
}

__global__ void __launch_bounds__(256) quant_down_int8_kernel(
        const uint4* __restrict__ down_bf16,
        const int* __restrict__ active_ptr,
        uint4* __restrict__ out_q_int8,
        float* __restrict__ out_scales,
        int max_rows, int scale_stride) {
    const int active = min(*active_ptr, max_rows);
    const int tid = threadIdx.x;
    const int wave = tid >> 6;
    const int lane = tid & 63;
    __shared__ float s_wave_max[2][4];

    union U4BF16 { uint4 v; unsigned short b[8]; };
    union U4I8 { uint4 v; int8_t c[16]; };

    int iter = 0;
    for (int row = blockIdx.x; row < active; row += gridDim.x, ++iter) {
        const int buf = iter & 1;
        const int64_t bf16_base = int64_t(row) * PullVecH + int64_t(tid) * 2;
        U4BF16 lo, hi;
        lo.v = down_bf16[bf16_base];
        hi.v = down_bf16[bf16_base + 1];

        float vals[16];
        float tmax = 0.0f;
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            float v0 = bf16_bits_to_float(lo.b[i]);
            float v1 = bf16_bits_to_float(hi.b[i]);
            vals[i] = v0;
            vals[i + 8] = v1;
            tmax = fmaxf(tmax, fmaxf(fabsf(v0), fabsf(v1)));
        }
        tmax = pull_wave64_max(tmax);
        if (lane == 0) s_wave_max[buf][wave] = tmax;
        __syncthreads();

        float row_max = fmaxf(fmaxf(s_wave_max[buf][0], s_wave_max[buf][1]),
                              fmaxf(s_wave_max[buf][2], s_wave_max[buf][3]));
        float scale = fmaxf(row_max * (1.0f / 127.0f), 1e-8f);
        float inv_scale = 1.0f / scale;
        if (tid < scale_stride) out_scales[int64_t(row) * scale_stride + tid] = scale;

        U4I8 q;
        #pragma unroll
        for (int i = 0; i < 16; ++i) {
            int qi = __float2int_rn(vals[i] * inv_scale);
            qi = max(-127, min(127, qi));
            q.c[i] = static_cast<int8_t>(qi);
        }
        out_q_int8[int64_t(row) * PullVecI8 + tid] = q.v;
    }
}

__global__ void __launch_bounds__(256) pull_combine_int8_kernel(
        const uint64_t* __restrict__ ptrs,
        const uint8_t* __restrict__ sym,
        const uint4* __restrict__ shared_out,
        float routed_scale,
        uint4* __restrict__ out,
        int tokens,
        int rank,
        int num_experts) {
    asm volatile("buffer_wbinvl1_vol\n" ::: "memory");
    const int token = blockIdx.x;
    if (token >= tokens) return;
    const int tid = threadIdx.x;

    __shared__ const uint4* s_src[PullTop];
    __shared__ float s_weight[PullTop];

    if (tid < PullTop) {
        const int slot = tid;
        const auto* ids = reinterpret_cast<const int64_t*>(
            sym + dcu_input_token_offset(8) + int64_t(PullCap) * (PullH + 4)) + token * PullTop;
        const auto* weights = reinterpret_cast<const float*>(
            sym + dcu_input_token_offset(8) + int64_t(PullCap) * (PullH + 4 + PullTop * 8)) + token * PullTop;

        const int expert = int(ids[slot]);
        const uint4* src_ptr = nullptr;
        float eff_w = 0.0f;
        const int local_experts = num_experts / 8;
        if (expert >= 0 && expert < num_experts) {
            const int peer = expert / local_experts;
            const int* inverse = reinterpret_cast<const int*>(ptrs[8 + peer]);
            const int row = inverse[(rank * PullCap + token) * PullTop + slot];
            if (row >= 0) {
                const float* scales = reinterpret_cast<const float*>(ptrs[16 + peer]);
                eff_w = weights[slot] * scales[row] * routed_scale;
                src_ptr = reinterpret_cast<const uint4*>(ptrs[peer]) + int64_t(row) * PullVecI8;
            }
        }
        s_src[slot] = src_ptr;
        s_weight[slot] = eff_w;
    }
    __syncthreads();

    const uint4* src_reg[PullTop];
    float w_reg[PullTop];
    #pragma unroll
    for (int slot = 0; slot < PullTop; ++slot) {
        src_reg[slot] = s_src[slot];
        w_reg[slot] = s_weight[slot];
    }

    union U4I8 { uint4 v; int8_t c[16]; };
    union U4BF16 { uint4 v; unsigned short b[8]; };

    U4I8 qvals[PullTop];
    #pragma unroll
    for (int slot = 0; slot < PullTop; ++slot) {
        if (src_reg[slot] != nullptr) {
            qvals[slot].v = src_reg[slot][tid];
        }
    }

    U4BF16 sh_lo, sh_hi;
    const int64_t out_base = int64_t(token) * PullVecH + int64_t(tid) * 2;
    if (shared_out != nullptr) {
        sh_lo.v = shared_out[out_base];
        sh_hi.v = shared_out[out_base + 1];
    }
    __builtin_amdgcn_sched_barrier(0);

    float total[16];
    if (shared_out != nullptr) {
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            total[i] = bf16_bits_to_float(sh_lo.b[i]);
            total[i + 8] = bf16_bits_to_float(sh_hi.b[i]);
        }
    } else {
        #pragma unroll
        for (int i = 0; i < 16; ++i) total[i] = 0.0f;
    }

    #pragma unroll
    for (int slot = 0; slot < PullTop; ++slot) {
        if (src_reg[slot] != nullptr) {
            const float w = w_reg[slot];
            #pragma unroll
            for (int i = 0; i < 16; ++i) {
                total[i] = fmaf(static_cast<float>(qvals[slot].c[i]), w, total[i]);
            }
        }
    }

    U4BF16 out_lo, out_hi;
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        out_lo.b[i] = float_to_bf16_bits(total[i]);
        out_hi.b[i] = float_to_bf16_bits(total[i + 8]);
    }
    out[out_base] = out_lo.v;
    out[out_base + 1] = out_hi.v;
}

__global__ void __launch_bounds__(256) pull_combine_int8_g32_kernel(
        const uint64_t* __restrict__ ptrs,
        const uint8_t* __restrict__ sym,
        const uint4* __restrict__ shared_out,
        float routed_scale,
        uint4* __restrict__ out,
        int tokens,
        int rank) {
    asm volatile("buffer_wbinvl1_vol\n" ::: "memory");
    const int token = blockIdx.x;
    if (token >= tokens) return;
    const int tid = threadIdx.x;

    __shared__ const uint4* s_src[PullTop];
    __shared__ const float* s_scale_ptr[PullTop];
    __shared__ float s_weight[PullTop];

    if (tid < PullTop) {
        const int slot = tid;
        const auto* ids = reinterpret_cast<const int64_t*>(
            sym + dcu_input_token_offset(8) + int64_t(PullCap) * (PullH + 4)) + token * PullTop;
        const auto* weights = reinterpret_cast<const float*>(
            sym + dcu_input_token_offset(8) + int64_t(PullCap) * (PullH + 4 + PullTop * 8)) + token * PullTop;

        const int expert = int(ids[slot]);
        const uint4* src_ptr = nullptr;
        const float* scale_ptr = nullptr;
        float eff_w = 0.0f;
        if (expert >= 0 && expert < 512) {
            const int peer = expert / 64;
            const int* inverse = reinterpret_cast<const int*>(ptrs[8 + peer]);
            const int row = inverse[(rank * PullCap + token) * PullTop + slot];
            if (row >= 0) {
                const float* scales = reinterpret_cast<const float*>(ptrs[16 + peer]);
                eff_w = weights[slot] * routed_scale;
                src_ptr = reinterpret_cast<const uint4*>(ptrs[peer]) + int64_t(row) * PullVecI8;
                scale_ptr = scales + int64_t(row) * 32;
            }
        }
        s_src[slot] = src_ptr;
        s_scale_ptr[slot] = scale_ptr;
        s_weight[slot] = eff_w;
    }
    __syncthreads();

    const int group_id = ((tid >> 5) << 2) | ((tid >> 1) & 3);
    const uint4* src_reg[PullTop];
    float w_reg[PullTop];
    #pragma unroll
    for (int slot = 0; slot < PullTop; ++slot) {
        src_reg[slot] = s_src[slot];
        if (src_reg[slot] != nullptr) {
            w_reg[slot] = s_weight[slot] * s_scale_ptr[slot][group_id];
        } else {
            w_reg[slot] = 0.0f;
        }
    }

    union U4I8 { uint4 v; int8_t c[16]; };
    union U4BF16 { uint4 v; unsigned short b[8]; };

    U4I8 qvals[PullTop];
    #pragma unroll
    for (int slot = 0; slot < PullTop; ++slot) {
        if (src_reg[slot] != nullptr) {
            qvals[slot].v = src_reg[slot][tid];
        }
    }

    U4BF16 sh_lo, sh_hi;
    const int64_t out_base = int64_t(token) * PullVecH + int64_t(tid) * 2;
    if (shared_out != nullptr) {
        sh_lo.v = shared_out[out_base];
        sh_hi.v = shared_out[out_base + 1];
    }
    __builtin_amdgcn_sched_barrier(0);

    float total[16];
    if (shared_out != nullptr) {
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            total[i] = bf16_bits_to_float(sh_lo.b[i]);
            total[i + 8] = bf16_bits_to_float(sh_hi.b[i]);
        }
    } else {
        #pragma unroll
        for (int i = 0; i < 16; ++i) total[i] = 0.0f;
    }

    #pragma unroll
    for (int slot = 0; slot < PullTop; ++slot) {
        if (src_reg[slot] != nullptr) {
            const float w = w_reg[slot];
            #pragma unroll
            for (int i = 0; i < 16; ++i) {
                total[i] = fmaf(static_cast<float>(qvals[slot].c[i]), w, total[i]);
            }
        }
    }

    U4BF16 out_lo, out_hi;
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        out_lo.b[i] = float_to_bf16_bits(total[i]);
        out_hi.b[i] = float_to_bf16_bits(total[i + 8]);
    }
    out[out_base] = out_lo.v;
    out[out_base + 1] = out_hi.v;
}

void pull_combine_int8_g32(torch::Tensor peer_ptrs_24, torch::Tensor sym,
                           const std::optional<torch::Tensor>& shared_out,
                           float routed_scale, torch::Tensor out, int rank) {
    const c10::cuda::CUDAGuard guard(sym.device());
    TORCH_CHECK(rank >= 0 && rank < 8, "invalid EP8 rank for pull_combine_int8_g32");
    check_tensor(peer_ptrs_24, sym, at::kLong, "peer_ptrs_24");
    check_tensor(out, sym, at::kBFloat16, "out");
    TORCH_CHECK(peer_ptrs_24.numel() == 24, "peer_ptrs_24 must hold 24 int64 pointers");
    TORCH_CHECK(out.dim() == 2 && out.size(1) == PullH && out.size(0) > 0 && out.size(0) <= PullCap);
    const uint4* sh_ptr = nullptr;
    if (shared_out.has_value()) {
        check_tensor(*shared_out, sym, at::kBFloat16, "shared_out");
        TORCH_CHECK(shared_out->sizes() == out.sizes());
        sh_ptr = reinterpret_cast<const uint4*>(shared_out->data_ptr());
    }
    int tokens = int(out.size(0));
    pull_combine_int8_g32_kernel<<<dim3(tokens), 256, 0, at::cuda::getCurrentHIPStream()>>>(
        reinterpret_cast<const uint64_t*>(peer_ptrs_24.data_ptr<int64_t>()),
        reinterpret_cast<const uint8_t*>(sym.data_ptr()),
        sh_ptr, routed_scale, reinterpret_cast<uint4*>(out.data_ptr()), tokens, rank);
    TORCH_CHECK(hipGetLastError() == hipSuccess, "W4A8 pull_combine_int8_g32 launch failed");
}

void quant_down_int8(torch::Tensor down_bf16, torch::Tensor active_rows,
                     torch::Tensor out_q_int8, torch::Tensor out_scales_fp32) {
    const c10::cuda::CUDAGuard guard(down_bf16.device());
    TORCH_CHECK(down_bf16.is_cuda() && down_bf16.is_contiguous() && down_bf16.scalar_type() == at::kBFloat16);
    TORCH_CHECK(down_bf16.dim() == 2 && down_bf16.size(1) == PullH);
    TORCH_CHECK(out_q_int8.is_cuda() && out_q_int8.is_contiguous() && out_q_int8.scalar_type() == at::kChar);
    TORCH_CHECK(out_q_int8.sizes() == down_bf16.sizes());
    TORCH_CHECK(out_scales_fp32.is_cuda() && out_scales_fp32.is_contiguous() && out_scales_fp32.scalar_type() == at::kFloat);
    TORCH_CHECK(out_scales_fp32.numel() == down_bf16.size(0) || out_scales_fp32.numel() == down_bf16.size(0) * 32);
    int scale_stride = int(out_scales_fp32.numel() / down_bf16.size(0));
    TORCH_CHECK(active_rows.is_cuda() && active_rows.scalar_type() == at::kInt && active_rows.numel() >= 1);
    int max_rows = int(down_bf16.size(0));
    int blocks = std::min(max_rows, 640);
    if (blocks <= 0) return;
    quant_down_int8_kernel<<<blocks, 256, 0, at::cuda::getCurrentHIPStream()>>>(
        reinterpret_cast<const uint4*>(down_bf16.data_ptr()),
        active_rows.data_ptr<int>(),
        reinterpret_cast<uint4*>(out_q_int8.data_ptr()),
        out_scales_fp32.data_ptr<float>(),
        max_rows, scale_stride);
    TORCH_CHECK(hipGetLastError() == hipSuccess, "W4A8 quant_down_int8 launch failed");
}

void pull_combine_int8(torch::Tensor peer_ptrs_24, torch::Tensor sym,
                       const std::optional<torch::Tensor>& shared_out,
                       float routed_scale, torch::Tensor out, int rank,
                       int num_experts = 512) {
    const c10::cuda::CUDAGuard guard(sym.device());
    TORCH_CHECK(rank >= 0 && rank < 8, "invalid EP8 rank for pull_combine_int8");
    check_tensor(peer_ptrs_24, sym, at::kLong, "peer_ptrs_24");
    check_tensor(out, sym, at::kBFloat16, "out");
    TORCH_CHECK(peer_ptrs_24.numel() == 24, "peer_ptrs_24 must hold 24 int64 pointers");
    TORCH_CHECK(out.dim() == 2 && out.size(1) == PullH && out.size(0) > 0 && out.size(0) <= PullCap);
    const uint4* sh_ptr = nullptr;
    if (shared_out.has_value()) {
        check_tensor(*shared_out, sym, at::kBFloat16, "shared_out");
        TORCH_CHECK(shared_out->sizes() == out.sizes());
        sh_ptr = reinterpret_cast<const uint4*>(shared_out->data_ptr());
    }
    int tokens = int(out.size(0));
    TORCH_CHECK(num_experts > 0 && (num_experts % 8) == 0, "invalid num_experts for pull_combine_int8");
    pull_combine_int8_kernel<<<dim3(tokens), 256, 0, at::cuda::getCurrentHIPStream()>>>(
        reinterpret_cast<const uint64_t*>(peer_ptrs_24.data_ptr<int64_t>()),
        reinterpret_cast<const uint8_t*>(sym.data_ptr()),
        sh_ptr, routed_scale, reinterpret_cast<uint4*>(out.data_ptr()), tokens, rank, num_experts);
    TORCH_CHECK(hipGetLastError() == hipSuccess, "W4A8 pull_combine_int8 launch failed");
}

void refresh_peer_inputs(torch::Tensor destination, torch::Tensor inverse_destination,
                         torch::Tensor source, torch::Tensor inverse_source,
                         torch::Tensor active) {
    const c10::cuda::CUDAGuard guard(destination.device());
    check_tensor(destination, destination, at::kBFloat16, "destination");
    check_tensor(source, destination, at::kBFloat16, "source");
    check_tensor(inverse_destination, destination, at::kInt, "inverse_destination");
    check_tensor(inverse_source, destination, at::kInt, "inverse_source");
    check_tensor(active, destination, at::kInt, "active");
    refresh_peer_inputs_kernel<<<1280, 256, 0, at::cuda::getCurrentHIPStream()>>>(
        reinterpret_cast<uint4*>(destination.data_ptr()),
        reinterpret_cast<int4*>(inverse_destination.data_ptr()),
        reinterpret_cast<const uint4*>(source.data_ptr()),
        reinterpret_cast<const int4*>(inverse_source.data_ptr()),
        active.data_ptr<int>());
    TORCH_CHECK(hipGetLastError() == hipSuccess, "W4A8 refresh_peer_inputs launch failed");
}

std::tuple<pybind11::bytes, int64_t, int64_t> ipc_export(torch::Tensor tensor) {
    const c10::cuda::CUDAGuard guard(tensor.device());
    hipDeviceptr_t base = 0;
    size_t length = 0;
    void* ptr = tensor.data_ptr();
    auto rc = hipMemGetAddressRange(&base, &length, reinterpret_cast<hipDeviceptr_t>(ptr));
    TORCH_CHECK(rc == hipSuccess, "hipMemGetAddressRange failed: ", int(rc));
    int64_t offset = reinterpret_cast<uint8_t*>(ptr) - reinterpret_cast<uint8_t*>(base);
    hipIpcMemHandle_t handle{};
    rc = hipIpcGetMemHandle(&handle, reinterpret_cast<void*>(base));
    TORCH_CHECK(rc == hipSuccess, "hipIpcGetMemHandle failed: ", int(rc));
    return std::make_tuple(
        pybind11::bytes(reinterpret_cast<const char*>(&handle), sizeof(handle)),
        offset,
        int64_t(length));
}

int64_t ipc_open(const std::string& handle_bytes) {
    TORCH_CHECK(handle_bytes.size() == sizeof(hipIpcMemHandle_t), "invalid HIP IPC handle length");
    hipIpcMemHandle_t handle{};
    std::memcpy(&handle, handle_bytes.data(), sizeof(handle));
    void* ptr = nullptr;
    auto rc = hipIpcOpenMemHandle(&ptr, handle, hipIpcMemLazyEnablePeerAccess);
    TORCH_CHECK(rc == hipSuccess, "hipIpcOpenMemHandle failed: ", int(rc));
    return reinterpret_cast<int64_t>(ptr);
}

void ipc_close(int64_t ptr) {
    auto rc = hipIpcCloseMemHandle(reinterpret_cast<void*>(ptr));
    TORCH_CHECK(rc == hipSuccess, "hipIpcCloseMemHandle failed: ", int(rc));
}
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
#ifdef W4A8_ROUTE_ONLY
    m.def("scatter_routes", &scatter_routes, pybind11::arg("sym"), pybind11::arg("routes"),
          pybind11::arg("y"), pybind11::arg("ranks"), pybind11::arg("experts"),
          pybind11::arg("capacity"), pybind11::arg("topk"), pybind11::arg("hidden"),
          pybind11::arg("rank"), pybind11::arg("vectorized"), pybind11::arg("padded_end") = std::nullopt);
    m.def("gather_routes", &gather_routes);
    m.def("prepare_and_gather_routes", &prepare_and_gather_routes,
          pybind11::arg("sym"), pybind11::arg("counts"), pybind11::arg("offsets"),
          pybind11::arg("staged"), pybind11::arg("inverse"), pybind11::arg("route_weights"),
          pybind11::arg("x"), pybind11::arg("scales"),
          pybind11::arg("ranks"), pybind11::arg("experts"), pybind11::arg("capacity"),
          pybind11::arg("topk"), pybind11::arg("hidden"), pybind11::arg("rank"),
          pybind11::arg("alignment"), pybind11::arg("launch_capacity") = -1,
          pybind11::arg("max_blocks") = 0);
    m.def("scatter_rank_partials", &scatter_rank_partials);
    m.def("send_int8_partials", &send_int8_partials,
          pybind11::arg("sym"), pybind11::arg("inverse"), pybind11::arg("route_weights"),
          pybind11::arg("down"), pybind11::arg("ranks"), pybind11::arg("experts"),
          pybind11::arg("capacity"), pybind11::arg("topk"), pybind11::arg("hidden"),
          pybind11::arg("rank"), pybind11::arg("launch_capacity") = -1,
          pybind11::arg("max_blocks") = 0);
    m.def("receive_int8_partials", &receive_int8_partials,
          pybind11::arg("sym"), pybind11::arg("y"), pybind11::arg("shared_out"),
          pybind11::arg("routed_scale"), pybind11::arg("ranks"), pybind11::arg("experts"),
          pybind11::arg("capacity"), pybind11::arg("topk"), pybind11::arg("hidden"),
          pybind11::arg("rank"));
#else
    m.def("scatter_routes", [](torch::Tensor sym, torch::Tensor routes, torch::Tensor y,
                               int ranks, int experts, int capacity, int topk, int hidden,
                               int rank, bool vectorized) {
        scatter_routes(sym, routes, y, ranks, experts, capacity, topk, hidden, rank, vectorized, std::nullopt);
    });
    m.def("gemm", &megamoe_w4a8::m_grouped_marlin_w4a8_gemm_nt_contiguous_hipc);
    m.def("gemm_int8_g32", &megamoe_w4a8::m_grouped_marlin_w4a8_gemm_nt_contiguous_hipc_int8_g32);
    m.def("count_routes", &count_routes);
    m.def("prepare_and_gather_routes", &prepare_and_gather_routes,
          pybind11::arg("sym"), pybind11::arg("counts"), pybind11::arg("offsets"),
          pybind11::arg("staged"), pybind11::arg("inverse"), pybind11::arg("route_weights"),
          pybind11::arg("x"), pybind11::arg("scales"),
          pybind11::arg("ranks"), pybind11::arg("experts"), pybind11::arg("capacity"),
          pybind11::arg("topk"), pybind11::arg("hidden"), pybind11::arg("rank"),
          pybind11::arg("alignment"), pybind11::arg("launch_capacity") = -1,
          pybind11::arg("max_blocks") = 0);
    m.def("gather_routes", [](torch::Tensor sym, torch::Tensor offsets, torch::Tensor routes,
                            torch::Tensor indices, torch::Tensor x, torch::Tensor scale,
                            int ranks, int experts, int capacity, int topk, int hidden, int rank,
                            bool device_rows, const std::optional<torch::Tensor>& inverse,
                            const std::optional<torch::Tensor>& route_weights) {
        gather_routes(sym, offsets, routes, indices, x, scale, ranks, experts, capacity,
                      topk, hidden, rank, device_rows, inverse, route_weights);
    });
    m.def("scatter_rank_partials", [](torch::Tensor sym, torch::Tensor inverse,
                                    torch::Tensor weights, torch::Tensor down,
                                    int ranks, int experts, int capacity, int topk, int hidden, int rank) {
        scatter_rank_partials(sym, inverse, weights, down, ranks, experts, capacity, topk, hidden, rank);
    });
    m.def("combine_routes", &combine_routes);
    m.def("pull_combine", &pull_combine,
          pybind11::arg("peer_ptrs"), pybind11::arg("sym"), pybind11::arg("group_map"),
          pybind11::arg("shared_out"), pybind11::arg("routed_scale"), pybind11::arg("out"),
          pybind11::arg("rank"), pybind11::arg("geometry") = 0);
    m.def("quant_down_int8", &quant_down_int8);
    m.def("pull_combine_int8_g32", &pull_combine_int8_g32,
          pybind11::arg("peer_ptrs_24"), pybind11::arg("sym"), pybind11::arg("shared_out"),
          pybind11::arg("routed_scale"), pybind11::arg("out"), pybind11::arg("rank"));
    m.def("pull_combine_int8", &pull_combine_int8,
          pybind11::arg("peer_ptrs_24"), pybind11::arg("sym"), pybind11::arg("shared_out"),
          pybind11::arg("routed_scale"), pybind11::arg("out"), pybind11::arg("rank"),
          pybind11::arg("num_experts") = 512);
    m.def("refresh_peer_inputs", &refresh_peer_inputs);
    m.def("ipc_export", &ipc_export);
    m.def("ipc_open", &ipc_open);
    m.def("ipc_close", &ipc_close);
#endif
}
