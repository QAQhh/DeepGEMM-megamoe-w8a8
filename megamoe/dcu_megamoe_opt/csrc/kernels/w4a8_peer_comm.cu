#include <hip/hip_runtime.h>
#include <mega_moe_dcu/layout.cuh>
#include <mega_moe_dcu/common.cuh>

namespace megamoe_peer_scatter {
using namespace deep_gemm::mega;
constexpr int capacity=4096, hidden=4096, ranks=8, topk=6;
__device__ __forceinline__ uint4* combine(unsigned char* peer) {
    auto offset=dcu_input_token_offset(ranks)+(long)capacity*(hidden+4+topk*12);
    return reinterpret_cast<uint4*>(peer+offset);
}
template<int waves,int order>
__global__ void scatter_owned_slots(unsigned char* sym,const int* __restrict__ inverse,
        const uint4* __restrict__ down,int rank,int bound){
    constexpr int rowsPerBlock=4/waves;
    int wave=threadIdx.x/64,lane=threadIdx.x%64,subrow=wave/waves;
    const int group=blockIdx.x/8;
    const int remote=((blockIdx.x&7)+rank)&7;
    const int token=group*rowsPerBlock+subrow;
    if(token>=bound)return;
    auto* dst=combine(dcu_peer_sym_buffer_ptrs(sym)[remote]);
    const int base=(remote*capacity+token)*topk;
#pragma unroll
    for(int j=0;j<topk;j++){
       const int slot=order?(j+remote)%6:j;
       const int source=inverse[base+slot];
       if(source<0)continue;
       const auto* src=down+(long)source*(hidden/8);
       auto* ptr=dst+((long)slot*capacity+token)*(hidden/8);
#pragma unroll
       for(int i=(wave%waves)*64+lane;i<hidden/8;i+=64*waves)ptr[i]=src[i];
    }
}
template<int waves>
__global__ void scatter_linear_slots(unsigned char* sym,const int* __restrict__ inverse,
    const uint4* __restrict__ down,int rank,int bound){
    constexpr int rows=4/waves;
    const int wave=threadIdx.x/64,id=(blockIdx.x/8)*rows+wave/waves,remote=((blockIdx.x&7)+rank)&7;
    if(id>=bound*6)return;
    const int slot=id/bound,token=id-slot*bound;
    const int row=inverse[(remote*capacity+token)*6+slot];
    if(row<0)return;
    auto* src=down+(long)row*512;
    auto* dst=combine(dcu_peer_sym_buffer_ptrs(sym)[remote])+((long)slot*capacity+token)*512;
#pragma unroll
    for(int i=(wave%waves)*64+threadIdx.x%64;i<512;i+=waves*64)dst[i]=src[i];
}
extern "C" __attribute__((visibility("default"))) int megamoe_scatter(unsigned char* sym,const int* inv,const uint4* down,int rank,int bound,int mode,hipStream_t stream){
    if(bound<=0||bound>capacity||rank<0||rank>=ranks)return 1;
#define CASE(m,w,o) case m:hipLaunchKernelGGL((scatter_owned_slots<w,o>),dim3(8*((bound+4/w-1)/(4/w))),dim3(256),0,stream,sym,inv,down,rank,bound);break;
#define SLOT(m,w) case m:hipLaunchKernelGGL((scatter_linear_slots<w>),dim3(8*((6*bound+4/w-1)/(4/w))),dim3(256),0,stream,sym,inv,down,rank,bound);break;
    switch(mode){CASE(1,1,0) CASE(2,2,0) CASE(3,4,0) CASE(4,1,1) CASE(5,2,1) SLOT(6,1) SLOT(7,2) SLOT(8,4) default:return 1;}
    return int(hipGetLastError());
}

}  // namespace megamoe_peer_scatter

namespace megamoe_peer_pull {

using namespace deep_gemm::mega;

constexpr int Cap = 4096;
constexpr int H = 4096;
constexpr int VecH = H / 8; // 512 uint4s (each uint4 = 8 bf16s = 16 bytes)
constexpr int Top = 6;
constexpr int Inv = 8 * Cap * Top;

__host__ __device__ __forceinline__ long combine_offset() {
    return dcu_input_token_offset(8) + long(Cap) * (H + 4 + Top * 12);
}

// Optional posted-write push of remote slots [0, PushSlots) where peer != self_rank.
// Note: gather_routes encodes routes[row] = (peer * Cap + token) * Top + slot (fixed Cap=4096 stride).
template<int PushSlots, int WavesPerRow>
__global__ void __launch_bounds__(256) push_remote_slots(
        unsigned char* __restrict__ sym,
        const int* __restrict__ routes,
        const uint4* __restrict__ down,
        const int* __restrict__ active,
        int self_rank,
        int bound) {
    if constexpr (PushSlots <= 0) return;
    constexpr int RowsPerBlock = 4 / WavesPerRow;
    const int wave = threadIdx.x / 64;
    const int lane = threadIdx.x % 64;
    const int row_in_block = wave / RowsPerBlock;
    const int wave_in_row = wave % WavesPerRow;
    const int end = *active;
    unsigned char** peer_ptrs = dcu_peer_sym_buffer_ptrs(sym);

    for (int row = blockIdx.x * RowsPerBlock + row_in_block; row < end; row += gridDim.x * RowsPerBlock) {
        const int task = routes[row];
        if (task < 0) continue;
        const int slot = task % Top;
        if (slot >= PushSlots) continue;
        const int peer = task / (Cap * Top);
        if (peer == self_rank || peer < 0 || peer >= 8) continue;
        const int token = (task / Top) % Cap;
        if (token >= bound) continue;
        const uint4* __restrict__ src = down + long(row) * VecH;
        uint4* __restrict__ dst = reinterpret_cast<uint4*>(peer_ptrs[peer] + combine_offset())
                                  + long(slot * Cap + token) * VecH;
        for (int col = wave_in_row * 64 + lane; col < VecH; col += WavesPerRow * 64) {
            __builtin_nontemporal_store(src[col].x, &dst[col].x);
            __builtin_nontemporal_store(src[col].y, &dst[col].y);
            __builtin_nontemporal_store(src[col].z, &dst[col].z);
            __builtin_nontemporal_store(src[col].w, &dst[col].w);
        }
    }
    return;
}

// Column-split zero-copy HIP IPC pull-combine supporting:
// - Arbitrary 0 < tokens <= 4096 (fixed Cap=4096 stride in inverse!)
// - Tunable (ColSplits, Threads) so both full 4096-token and compact 64/352-token layers saturate all 80 CUs
// - Parallel 6-lane metadata + single-hop remote inverse lookup into LDS once per block
// - Zero-copy local HBM read when peer == rank, xGMI remote read when peer != rank
// - Exact canonical `owner = 0..7` BF16 group rounding (0 bit mismatches!)
// - Optional in-register `out = bf16(float(shared_out) + routed_scale * float(routed_bf16))` fusion (0 bit mismatches!)
template<int ColSplits, int Threads, int PushSlots>
__global__ void __launch_bounds__(Threads) hybrid_pull_combine_split(
        const uint64_t* __restrict__ ptrs,
        const unsigned char* __restrict__ sym,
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

    __shared__ const uint4* s_src[Top];
    __shared__ float s_weight[Top];
    __shared__ unsigned s_owner_slots[8];
    __shared__ unsigned s_valid_mask;

    if (threadIdx.x < 8) {
        s_owner_slots[threadIdx.x] = 0u;
        if (threadIdx.x == 0) s_valid_mask = 0u;
    }
    __syncthreads();

    // Parallel 6-lane metadata + remote inverse lookup (issues all 6 xGMI scalar loads concurrently!)
    if (threadIdx.x < Top) {
        const int slot = threadIdx.x;
        const auto* ids = reinterpret_cast<const int64_t*>(
            sym + dcu_input_token_offset(8) + long(Cap) * (H + 4)) + token * Top;
        const auto* weights = reinterpret_cast<const float*>(
            sym + dcu_input_token_offset(8) + long(Cap) * (H + 4 + Top * 8)) + token * Top;

        const int expert = int(ids[slot]);
        const uint4* src_ptr = nullptr;
        float w = 0.0f;
        if (expert >= 0 && expert < 512) {
            const int peer = expert / 64;
            const int* inverse = reinterpret_cast<const int*>(ptrs[8 + peer]);
            const int row = inverse[(rank * Cap + token) * Top + slot];
            if (row >= 0) {
                w = weights[slot];
                if (peer == rank) {
                    src_ptr = reinterpret_cast<const uint4*>(ptrs[rank]) + long(row) * VecH;
                } else if (slot < PushSlots) {
                    src_ptr = reinterpret_cast<const uint4*>(sym + combine_offset()) + long(slot * Cap + token) * VecH;
                } else {
                    src_ptr = reinterpret_cast<const uint4*>(ptrs[peer]) + long(row) * VecH;
                }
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
    float w_reg[Top];
    const uint4* src_reg[Top];
    #pragma unroll
    for (int slot = 0; slot < Top; ++slot) {
        w_reg[slot] = s_weight[slot];
        src_reg[slot] = s_src[slot];
    }
    unsigned owner_mask[8];
    #pragma unroll
    for (int owner = 0; owner < 8; ++owner) {
        owner_mask[owner] = s_owner_slots[owner];
    }

    constexpr int ColsPerBlock = VecH / ColSplits;
    constexpr int ColsPerThread = ColsPerBlock / Threads;
    const int col_base = col_group * ColsPerBlock;
    union Value { uint4 v; unsigned short bits[8]; };

    #pragma unroll
    for (int c = 0; c < ColsPerThread; ++c) {
        const int column = col_base + c * Threads + threadIdx.x;
        Value values[Top];
        #pragma unroll
        for (int slot = Top - 1; slot >= 0; --slot) {
            if (valid_slots & (1u << slot)) {
                values[slot].v = src_reg[slot][column];
            }
        }
        Value sh_val;
        if (shared_out != nullptr) {
            sh_val.v = shared_out[long(token) * VecH + column];
        }
        __builtin_amdgcn_sched_barrier(0);

        float total[8] = {};
        #pragma unroll
        for (int owner = 0; owner < 8; ++owner) {
            const unsigned slots = owner_mask[owner];
            if (!slots) continue;
            float partial[8] = {};
            #pragma unroll
            for (int slot = 0; slot < Top; ++slot) {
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
        out[long(token) * VecH + column] = result.v;
    }
    return;
}

extern "C" __attribute__((visibility("default"))) int megamoe_hybrid_push(
        unsigned char* sym, const int* routes, const uint4* down, const int* active,
        int self_rank, int bound, int push_slots, int blocks, hipStream_t stream) {
    if (push_slots <= 0) return 0;
    if (blocks < 1 || blocks > 4096) return -1;
    switch (push_slots) {
        case 1: push_remote_slots<1, 2><<<blocks, 256, 0, stream>>>(sym, routes, down, active, self_rank, bound); break;
        case 2: push_remote_slots<2, 2><<<blocks, 256, 0, stream>>>(sym, routes, down, active, self_rank, bound); break;
        case 3: push_remote_slots<3, 2><<<blocks, 256, 0, stream>>>(sym, routes, down, active, self_rank, bound); break;
        default: return -2;
    }
    return int(hipGetLastError());
}

// `geometry` selects (ColSplits, Threads):
//   0 = auto (tokens <= 512 -> (8, 64), tokens > 512 -> best full-width geometry)
//   256 = (1, 256) [1 block/token, 2 cols/thread]
//   257 = (2, 256) [2 blocks/token, 1 col/thread]
//   128 = (4, 128) [4 blocks/token, 1 col/thread]
//    64 = (8,  64) [8 blocks/token, 1 col/thread, single-wavefront]
//   512 = (1, 512) [1 block/token, 1 col/thread]
extern "C" __attribute__((visibility("default"))) int megamoe_hybrid_combine(
        const unsigned char* ptrs, const unsigned char* sym, const int* group_map,
        const void* shared_out, float routed_scale, uint4* out,
        int tokens, int rank, int geometry, int push_slots, hipStream_t stream) {
    if (rank < 0 || rank >= 8 || tokens <= 0 || tokens > Cap) return -1;
    if (push_slots != 0) return -2;
    int geom = geometry;
    if (geom == 0) {
        geom = (tokens <= 128) ? 128 : 256;
    }
    const auto* p64 = reinterpret_cast<const uint64_t*>(ptrs);
    const auto* sh = reinterpret_cast<const uint4*>(shared_out);
    switch (geom) {
        case 256:
            hybrid_pull_combine_split<1, 256, 0><<<dim3(tokens), 256, 0, stream>>>(
                p64, sym, group_map, sh, routed_scale, out, tokens, rank);
            break;
        case 257:
            hybrid_pull_combine_split<2, 256, 0><<<dim3(2, tokens), 256, 0, stream>>>(
                p64, sym, group_map, sh, routed_scale, out, tokens, rank);
            break;
        case 128:
            hybrid_pull_combine_split<4, 128, 0><<<dim3(4, tokens), 128, 0, stream>>>(
                p64, sym, group_map, sh, routed_scale, out, tokens, rank);
            break;
        case 64:
            hybrid_pull_combine_split<8, 64, 0><<<dim3(8, tokens), 64, 0, stream>>>(
                p64, sym, group_map, sh, routed_scale, out, tokens, rank);
            break;
        case 512:
            hybrid_pull_combine_split<1, 512, 0><<<dim3(tokens), 512, 0, stream>>>(
                p64, sym, group_map, sh, routed_scale, out, tokens, rank);
            break;
        default:
            return -3;
    }
    return int(hipGetLastError());
}

// Keep full backward-compatible ABI with scatter-pull-v4.so as well!
extern "C" __attribute__((visibility("default"))) int megamoe_pull_direct_combine(
        const unsigned char* ptrs, const unsigned char* sym,
        const int* group_map, uint4* out, int tokens, int rank, int threads, hipStream_t stream) {
    int g = (tokens <= 128) ? 128 : ((threads == 64 || threads == 128 || threads == 256 || threads == 257 || threads == 512) ? ((threads == 64) ? 256 : threads) : 256);
    return megamoe_hybrid_combine(ptrs, sym, group_map, nullptr, 1.0f, out, tokens, rank, g, 0, stream);
}
extern "C" __attribute__((visibility("default"))) int megamoe_pull_prefetch_combine(
        const unsigned char* ptrs, const unsigned char* sym,
        const int* group_map, uint4* out, int tokens, int rank, int threads, hipStream_t stream) {
    int g = (tokens <= 128) ? 128 : ((threads == 64 || threads == 128 || threads == 256 || threads == 257 || threads == 512) ? ((threads == 64) ? 256 : threads) : 256);
    return megamoe_hybrid_combine(ptrs, sym, group_map, nullptr, 1.0f, out, tokens, rank, g, 0, stream);
}
extern "C" __attribute__((visibility("default"))) int megamoe_ipc_export(void* pointer, hipIpcMemHandle_t* handle, size_t* offset, size_t* length) {
    hipDeviceptr_t base;
    auto rc = hipMemGetAddressRange(&base, length, reinterpret_cast<hipDeviceptr_t>(pointer));
    if (rc != hipSuccess) return int(rc);
    *offset = reinterpret_cast<unsigned char*>(pointer) - reinterpret_cast<unsigned char*>(base);
    return int(hipIpcGetMemHandle(handle, reinterpret_cast<void*>(base)));
}
extern "C" __attribute__((visibility("default"))) int megamoe_ipc_open(const hipIpcMemHandle_t* handle, void** pointer) {
    return int(hipIpcOpenMemHandle(pointer, *handle, hipIpcMemLazyEnablePeerAccess));
}
extern "C" __attribute__((visibility("default"))) int megamoe_ipc_close(void* pointer) { return int(hipIpcCloseMemHandle(pointer)); }

__global__ void refresh_peer_inputs(
        uint4* destination, int4* inverse_destination,
        const uint4* source, const int4* inverse_source, const int* active) {
    const long thread = long(blockIdx.x) * blockDim.x + threadIdx.x;
    if (destination != source)
        for (long i = thread; i < long(*active) * VecH; i += long(gridDim.x) * blockDim.x) destination[i] = source[i];
    if (inverse_destination != inverse_source)
        for (int i = int(thread); i < Inv / 4; i += gridDim.x * blockDim.x) inverse_destination[i] = inverse_source[i];
    return;
}
extern "C" __attribute__((visibility("default"))) int megamoe_refresh_peer_inputs(
        uint4* destination, int4* inverse_destination,
        const uint4* source, const int4* inverse_source, const int* active, hipStream_t stream) {
    refresh_peer_inputs<<<1280, 256, 0, stream>>>(destination, inverse_destination, source, inverse_source, active);
    return int(hipGetLastError());
}
}  // namespace megamoe_peer_pull
