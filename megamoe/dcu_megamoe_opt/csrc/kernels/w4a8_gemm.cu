// Adapted from deepgemm edf18625ad609e2be8f9b8a91076e422ec223204.
// See W4A8_ORIGIN.md for source provenance.
#include <hip/hip_runtime.h>
#include <hip/hip_fp16.h>
#include "hip/hip_bf16.h"
#include <torch/all.h>
#include <ATen/hip/HIPContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <hip/hip_hcc.h>
#include <vector>

#include "w4a8_intrinsics.h"
#define DEBUG 0

using half_t = __half;
using bhalf_t = __hip_bfloat16;

#define DIVIDE(x, size) (((x) + (size) - 1) / (size))

#define DG_HIP_CHECK(call)                                                   \
  do {                                                                       \
    hipError_t err = (call);                                                  \
    TORCH_CHECK(                                                              \
        err == hipSuccess, #call " failed: ", hipGetErrorString(err));       \
  } while (0)


template <typename T, typename T_hidden = bhalf_t>
struct GemmParams_w4a8_contiguous {
    GemmParams_w4a8_contiguous(
        const T* ptr_A,
        const T* ptr_B0,
        T_hidden* ptr_C,
        float* ptr_A_scale,
        float* ptr_B_scale,
        const int32_t* m_indices,
        uint32_t size_m,
        uint32_t size_n,
        uint32_t size_k,
        uint32_t stride_asm,
        uint32_t stride_bse,
        uint32_t stride_bsn,
        uint32_t stride_bsk,
        uint32_t num_experts)
        : ptr_A(ptr_A),
          ptr_B0(ptr_B0),
          ptr_C(ptr_C),
          ptr_A_scale(ptr_A_scale),
          ptr_B_scale(ptr_B_scale),
          m_indices(m_indices),
          size_m(size_m),
          size_n(size_n),
          size_k(size_k),
          stride_asm(stride_asm),
          stride_bse(stride_bse),
          stride_bsn(stride_bsn),
          stride_bsk(stride_bsk),
          num_experts(num_experts) {}

    const T* ptr_A;
    const T* ptr_B0;
    T_hidden* ptr_C;
    float* ptr_A_scale;
    float* ptr_B_scale;
    const int32_t* m_indices;
    uint32_t size_m;
    uint32_t size_n;
    uint32_t size_k;
    uint32_t stride_asm;
    uint32_t stride_bse;
    uint32_t stride_bsn;
    uint32_t stride_bsk;
    uint32_t num_experts;
};
template<bool Is_store_A, 
    int A_prefetch_level, 
    int B_prefetch_level, 
    int WARP_NUM,
    int BLOCK_M, 
    int BLOCK_N, 
    int BLOCK_K, 
    int WARP_M,  
    int WARP_N,  
    int WARP_K,  
    int STAGE,  
    int GROUP_N,
    int GROUP_K,
    int SIZE_K,
    typename Element, 
    typename ElementAccum = int32_t,
    int N_LOOP_NUM = 4,
    bool ABC_ORDER = false,
    bool LDS_SWIZZLE = false,
    bool VECTOR_A = false>
__forceinline__ __device__ void  gemm_nt_marlin_prefill_w4a8(
    const Element* input_ptr, 
    const Element* weight_ptr, 
    Element* A_lds,
    Element* B_lds,
    float* input_scale_ptr,
    float* weight_scale_ptr,
    int max_n_len_offset, 
    union_vec_opt<Element,WARP_K/4> A_reg[][STAGE],
    union_vec_opt<Element,WARP_K/4> B_reg[][2][STAGE],
    intx4 C_reg[][(WARP_M/16)*(WARP_N/16)],
    int warp_id, 
    int seqlen_A_stride,
    int seqlen_B_stride,
    int scale_A_stride_m,
    int scale_A_stride_k,
    int scale_B_stride_e,
    int scale_B_stride_n,
    int scale_B_stride_k,
    const int bidx

    ) {

        constexpr int n_loop_num = N_LOOP_NUM;
        
    const int size_k = (SIZE_K == 0) ? seqlen_A_stride : SIZE_K;
    const int k_loop_count = size_k / 128;

    int lane_id = threadIdx.x & 63;
    int row_id = lane_id % 16;
    int col_id = lane_id / 16;
    constexpr int MFMA_M = 16;
    constexpr int MFMA_N = 16;
    constexpr int MFMA_K = 32;
    constexpr int READ_K = 64;
    constexpr int warp_k_num = BLOCK_K / WARP_K;
    constexpr int warp_n_num = BLOCK_N / WARP_N;
    int warp_k_id = warp_id % warp_k_num;
    int warp_n_id = (warp_id / warp_k_num) % warp_n_num;
    int warp_m_id = warp_id / (warp_k_num * warp_n_num);

    const int size_n = scale_B_stride_e;

    const int stage_offset = warp_k_num * WARP_K;
    const int stage_offset_b = warp_k_num * (WARP_K / 2 ) * size_n;
    const int lds_stage_offset = BLOCK_M * WARP_K;
    const int lds_m_offset = warp_m_id * WARP_M * WARP_K;

    constexpr int A_LOAD_GROUPS = 4 / warp_n_num;
    constexpr int VECTOR_A_GROUPS = BLOCK_M / (WARP_NUM * 16) > 0 ? BLOCK_M / (WARP_NUM * 16) : 1;
    constexpr int A_PREFETCH_COUNT = VECTOR_A ? 2 * VECTOR_A_GROUPS :
        2 * (WARP_M / MFMA_M) * (WARP_K / READ_K) * A_LOAD_GROUPS;
    static_assert(!VECTOR_A || BLOCK_M % (WARP_NUM * 16) == 0);
    constexpr bool FORCE_B_DESCRIPTOR = !(BLOCK_M == 64 && BLOCK_N == 128 && N_LOOP_NUM == 4);
    int g_row_A[WARP_M / MFMA_M][A_LOAD_GROUPS];
    int g_row_B[WARP_N / MFMA_N];
    int g_row_A_vector[VECTOR_A_GROUPS];

    auto g_input = tcp_cache_swizzle_func_b8<VECTOR_A ? 64 : 128, Element>(input_ptr);
    if constexpr (VECTOR_A) {
        #pragma unroll
        for (int group = 0; group < VECTOR_A_GROUPS; ++group) {
            const int tile = warp_id + group * WARP_NUM;
            const int row = std::min(bidx * BLOCK_M + tile * 16 + row_id, max_n_len_offset - 1);
            g_row_A_vector[group] = row * size_k + col_id * 16;
        }
    }

    #pragma unroll
    for(int n_tile = 0; n_tile < WARP_N / 32; n_tile++){

        int s_index = (warp_n_id  * (WARP_N / 32)  + n_tile ) * 32 * 32;
        int index = s_index + row_id  * 2 * 8  + col_id * 32 * 8;

            g_row_B[n_tile ] = index ;

    }

    int A_index = warp_n_id;
    

    #pragma unroll
    for(int m_tile = 0; m_tile < WARP_M / MFMA_M; m_tile++){

           

        #pragma unroll
        for (int group = 0; group < A_LOAD_GROUPS; ++group) {
            const int producer = A_index + group * warp_n_num;
            int s_offset = bidx * BLOCK_M + warp_m_id * WARP_M + m_tile * MFMA_M + producer*4;
            int row = std::min(s_offset + col_id, max_n_len_offset - 1);
            const int column = LDS_SWIZZLE ? row_id ^ ((((producer * 4 + col_id) >> 1) & 3) << 2) : row_id;
            g_row_A[m_tile][group] = row * size_k + column * 4;
        }
            

    }

    int kloop = 0;
    int k_start = warp_k_id * (WARP_K ) + kloop * (128);
    
    int i =0;

    if constexpr (VECTOR_A) {
        #pragma unroll
        for (int group = 0; group < VECTOR_A_GROUPS; ++group)
            load_a_dwordx4_lds(A_lds, g_input, (warp_id + group * WARP_NUM) * 1024,
                              k_start, g_row_A_vector[group]);
    } else {
        #pragma unroll
        for(int m_tile = 0; m_tile < WARP_M / MFMA_M; m_tile++){
            #pragma unroll
            for(int k_tile = 0; k_tile < WARP_K / READ_K; k_tile++){
                #pragma unroll
                for (int group = 0; group < A_LOAD_GROUPS; ++group)
                    inline_buffer_load_dword_lds(A_lds, g_input, (lds_m_offset + m_tile * 16 * WARP_K + (A_index + group * warp_n_num) * 4 * WARP_K) / 4, (k_tile * READ_K + k_start) / 4, g_row_A[m_tile][group] / 4);
            }
        }
    }
    

    i = 1;

    
    k_start += stage_offset;

    if constexpr (VECTOR_A) {
        #pragma unroll
        for (int group = 0; group < VECTOR_A_GROUPS; ++group)
            load_a_dwordx4_lds(A_lds, g_input, lds_stage_offset + (warp_id + group * WARP_NUM) * 1024,
                              k_start, g_row_A_vector[group]);
    } else {
        #pragma unroll
        for(int m_tile = 0; m_tile < WARP_M / MFMA_M; m_tile++){
            #pragma unroll
            for(int k_tile = 0; k_tile < WARP_K / READ_K; k_tile++){
                #pragma unroll
                for (int group = 0; group < A_LOAD_GROUPS; ++group)
                    inline_buffer_load_dword_lds(A_lds, g_input, (lds_m_offset + m_tile * 16 * WARP_K + (A_index + group * warp_n_num) * 4 * WARP_K + lds_stage_offset) / 4, (k_tile * READ_K + k_start) / 4, g_row_A[m_tile][group] / 4);
            }
        }
    }

for(kloop  ;kloop < k_loop_count ;kloop++){

    __builtin_amdgcn_sched_barrier(0);
    vmcnt_wait(0);

    int k_start_b = warp_k_id * (WARP_K / 2 ) * size_n  + kloop * (128 / 2) * size_n;
    

    
    

    
    

        

        

    

    

   

    

    
    union {
        vec<int, 4> v;
        uint32_t i[4];
    } weight_reg_tmp[ WARP_N / 32][2][STAGE];
    

if constexpr (STAGE == 2){

const Element* cur_weight_ptr = weight_ptr ;

int i =0;        
int stage_b_flag =0;
int n_loop =0;

__builtin_amdgcn_sched_barrier(0);
#pragma unroll
for(int n_tile = 0; n_tile < WARP_N / 32; n_tile++){

        #pragma unroll
        for(int k_tile = 0; k_tile < WARP_K / READ_K; k_tile++){
            

        buffer_load_reg_dwordx4_w4a8<FORCE_B_DESCRIPTOR>(cur_weight_ptr, weight_reg_tmp[n_tile ][stage_b_flag][i].v, k_tile * 32 * size_n + k_start_b , g_row_B[n_tile ] );
        
        }

}

__builtin_amdgcn_sched_barrier(0);

i = 1;

k_start_b += stage_offset_b;

      
__builtin_amdgcn_sched_barrier(0);

#pragma unroll
for(int n_tile = 0; n_tile < WARP_N / 32; n_tile++){

        #pragma unroll
        for(int k_tile = 0; k_tile < WARP_K / READ_K; k_tile++){
            

        buffer_load_reg_dwordx4_w4a8<FORCE_B_DESCRIPTOR>(cur_weight_ptr, weight_reg_tmp[n_tile ][stage_b_flag][i].v, k_tile * 32 * size_n + k_start_b, g_row_B[n_tile ]   );
            
        }

}
__builtin_amdgcn_sched_barrier(0);

vmcnt_wait(2 *( WARP_N / 32 ) );

    #pragma unroll
    for(int i =0;i<2;i++){
        #pragma unroll
        for(int m_tile = 0; m_tile < WARP_M / MFMA_M; m_tile++){
            #pragma unroll
            for(int k_tile = 0; k_tile < WARP_K / READ_K; k_tile++){ 
                int s_index = lds_m_offset + m_tile * 16 * WARP_K + i * lds_stage_offset;
                const int column = LDS_SWIZZLE ? col_id ^ ((row_id >> 1) & 3) : col_id;
                const int offset = VECTOR_A ? col_id * 256 + row_id * 16 : row_id * 64 + column * 16;
                A_reg[m_tile][i].int4_array[k_tile] = *( vec<Element, 16> *) (&A_lds[s_index + offset]);

            }
        } 
    }

// All waves must finish consuming A before the next K prefetch reuses LDS.
asm volatile("s_waitcnt lgkmcnt(0)\n\ts_barrier" ::: "memory");

k_start_b = warp_k_id * (WARP_K / 2 ) * size_n  + kloop * (WARP_K * 2 / 2) * size_n;

n_loop ++;

for(n_loop;n_loop < n_loop_num;n_loop++)
{

stage_b_flag ^= 1;
cur_weight_ptr  +=   BLOCK_N * 32;
int i =0;

__builtin_amdgcn_sched_barrier(0);

#pragma unroll
for(int n_tile = 0; n_tile < WARP_N / 32; n_tile++){

        #pragma unroll
        for(int k_tile = 0; k_tile < WARP_K / READ_K; k_tile++){
            

        buffer_load_reg_dwordx4_w4a8<FORCE_B_DESCRIPTOR>(cur_weight_ptr, weight_reg_tmp[n_tile ][stage_b_flag][i].v, k_tile * 32 * size_n + k_start_b , g_row_B[n_tile ]);
        

        }

}
__builtin_amdgcn_sched_barrier(0);

i = 1;

k_start_b += stage_offset_b;
        
__builtin_amdgcn_sched_barrier(0);
#pragma unroll
for(int n_tile = 0; n_tile < WARP_N / 32; n_tile++){

        #pragma unroll
        for(int k_tile = 0; k_tile < WARP_K / READ_K; k_tile++){
            

        buffer_load_reg_dwordx4_w4a8<FORCE_B_DESCRIPTOR>(cur_weight_ptr, weight_reg_tmp[n_tile ][stage_b_flag][i].v, k_tile * 32 * size_n + k_start_b , g_row_B[n_tile ] );
        
        }

}
__builtin_amdgcn_sched_barrier(0);

   

__builtin_amdgcn_sched_barrier(0);
vmcnt_only_wait( 3* ( WARP_N / 32 ));

    
n_loop--;
i = 0;
stage_b_flag ^= 1;

__builtin_amdgcn_sched_barrier(0);

__builtin_amdgcn_sched_barrier(0);

    

    #pragma unroll
    for(int n_tile = 0; n_tile < WARP_N / 32; n_tile++){
        #pragma unroll
        for(int it = 0 ;it < 2 ; it++){
            
            uint32_t packed_val[2];
            #pragma unroll
            for(int k_tile = 0; k_tile < WARP_K / MFMA_K; k_tile++){

                packed_val[k_tile] = *(uint32_t*)(&(weight_reg_tmp[n_tile ][stage_b_flag][i].i[it * 2 +k_tile])) ;

            }  
            #pragma unroll
            for(int k_tile = 0; k_tile < WARP_K / MFMA_K; k_tile++){
                uint32_t packed_val_first = packed_val[k_tile] & 0xf0f0f0f0;
                uint32_t packed_val_second = (packed_val[k_tile] << 4) &  0xf0f0f0f0;
                B_reg[n_tile * 2 + it][stage_b_flag][i].int2_array[k_tile][0] = *(int*)&packed_val_first;
                B_reg[n_tile * 2 + it][stage_b_flag][i].int2_array[k_tile][1] = *(int*)&packed_val_second;
            } 
        }
    }

__builtin_amdgcn_sched_barrier(0);

#pragma unroll 
for(int m_tile = 0; m_tile <  WARP_M / MFMA_M; m_tile++){
    #pragma unroll
    for(int n_tile = 0; n_tile < WARP_N / 32; n_tile++){
        #pragma unroll
        for(int it = 0 ;it < 2 ; it++){
            #pragma unroll
            for(int k_tile = 0; k_tile < WARP_K / MFMA_K; k_tile++){
                       
                if constexpr (ABC_ORDER) {
                    C_reg[n_loop][m_tile*(WARP_N/MFMA_N) + n_tile * 2 + it] = mmac<Element>(
                                *( vec<Element, 8> *)(&A_reg[m_tile][i].int8t_array[k_tile]), 
                                *( vec<Element, 8> *)(&B_reg[n_tile * 2 + it][stage_b_flag][i].int8t_array[k_tile]), 
                                C_reg[n_loop][m_tile*(WARP_N/MFMA_N) + n_tile * 2 + it]);
                } else {
                    C_reg[n_loop][m_tile*(WARP_N/MFMA_N) + n_tile * 2 + it] = mmac<Element>(
                                *( vec<Element, 8> *)(&B_reg[n_tile * 2 + it][stage_b_flag][i].int8t_array[k_tile]), 
                                *( vec<Element, 8> *)(&A_reg[m_tile][i].int8t_array[k_tile]), 
                                C_reg[n_loop][m_tile*(WARP_N/MFMA_N) + n_tile * 2 + it]);
                }
            }
        }
    }
}

__builtin_amdgcn_sched_barrier(0);

vmcnt_only_wait( 2* ( WARP_N / 32 ));

i = 1;

__builtin_amdgcn_sched_barrier(0);

    

            

    #pragma unroll
    for(int n_tile = 0; n_tile < WARP_N / 32; n_tile++){
        #pragma unroll
        for(int it = 0 ;it < 2 ; it++){
            
            uint32_t packed_val[2];
            #pragma unroll
            for(int k_tile = 0; k_tile < WARP_K / MFMA_K; k_tile++){

                packed_val[k_tile] = *(uint32_t*)(&(weight_reg_tmp[n_tile ][stage_b_flag][i].i[it * 2 +k_tile])) ;

            }  
            #pragma unroll
            for(int k_tile = 0; k_tile < WARP_K / MFMA_K; k_tile++){
                uint32_t packed_val_first = packed_val[k_tile] & 0xf0f0f0f0;
                uint32_t packed_val_second = (packed_val[k_tile] << 4) &  0xf0f0f0f0;
                B_reg[n_tile * 2 + it][stage_b_flag][i].int2_array[k_tile][0] = *(int*)&packed_val_first;
                B_reg[n_tile * 2 + it][stage_b_flag][i].int2_array[k_tile][1] = *(int*)&packed_val_second;
            } 
        }
    }

__builtin_amdgcn_sched_barrier(0);

#pragma unroll
for(int m_tile = 0; m_tile < WARP_M / MFMA_M; m_tile++){
    #pragma unroll
    for(int n_tile = 0; n_tile < WARP_N / 32; n_tile++){
        #pragma unroll
        for(int it = 0 ;it < 2 ; it++){
            #pragma unroll
            for(int k_tile = 0; k_tile < WARP_K / MFMA_K; k_tile++){
                
                if constexpr (ABC_ORDER) {
                    C_reg[n_loop][m_tile*(WARP_N/MFMA_N) + n_tile * 2 + it] = mmac<Element>(
                                *( vec<Element, 8> *)(&A_reg[m_tile][i].int8t_array[k_tile]), 
                                *( vec<Element, 8> *)(&B_reg[n_tile * 2 + it][stage_b_flag][i].int8t_array[k_tile]), 
                                C_reg[n_loop][m_tile*(WARP_N/MFMA_N) + n_tile * 2 + it]);
                } else {
                    C_reg[n_loop][m_tile*(WARP_N/MFMA_N) + n_tile * 2 + it] = mmac<Element>(
                                *( vec<Element, 8> *)(&B_reg[n_tile * 2 + it][stage_b_flag][i].int8t_array[k_tile]), 
                                *( vec<Element, 8> *)(&A_reg[m_tile][i].int8t_array[k_tile]), 
                                C_reg[n_loop][m_tile*(WARP_N/MFMA_N) + n_tile * 2 + it]);
                }
            }
        }
    }
}

    
__builtin_amdgcn_sched_barrier(0);
stage_b_flag ^= 1;
n_loop ++;

k_start_b = warp_k_id * (WARP_K / 2 ) * size_n  + kloop * (WARP_K * 2 / 2) * size_n;
   
}

    n_loop--;   
    if(kloop <  k_loop_count - 1 ) {

        kloop++;
        k_start = warp_k_id * (WARP_K ) + kloop * (128);

        i =0;

        if constexpr (VECTOR_A) {
            #pragma unroll
            for (int group = 0; group < VECTOR_A_GROUPS; ++group)
                load_a_dwordx4_lds(A_lds, g_input, (warp_id + group * WARP_NUM) * 1024,
                                  k_start, g_row_A_vector[group]);
        } else {
            #pragma unroll
            for(int m_tile = 0; m_tile < WARP_M / MFMA_M; m_tile++){
                #pragma unroll
                for(int k_tile = 0; k_tile < WARP_K / READ_K; k_tile++){
                    #pragma unroll
                    for (int group = 0; group < A_LOAD_GROUPS; ++group)
                        inline_buffer_load_dword_lds(A_lds, g_input, (lds_m_offset + m_tile * 16 * WARP_K + (A_index + group * warp_n_num) * 4 * WARP_K) / 4, (k_tile * READ_K + k_start) / 4, g_row_A[m_tile][group] / 4);
                }
            }
        }
        

        i = 1;

        
        k_start += stage_offset;

        if constexpr (VECTOR_A) {
            #pragma unroll
            for (int group = 0; group < VECTOR_A_GROUPS; ++group)
                load_a_dwordx4_lds(A_lds, g_input, lds_stage_offset + (warp_id + group * WARP_NUM) * 1024,
                                  k_start, g_row_A_vector[group]);
        } else {
            #pragma unroll
            for(int m_tile = 0; m_tile < WARP_M / MFMA_M; m_tile++){
                #pragma unroll
                for(int k_tile = 0; k_tile < WARP_K / READ_K; k_tile++){
                    #pragma unroll
                    for (int group = 0; group < A_LOAD_GROUPS; ++group)
                        inline_buffer_load_dword_lds(A_lds, g_input, (lds_m_offset + m_tile * 16 * WARP_K + (A_index + group * warp_n_num) * 4 * WARP_K + lds_stage_offset) / 4, (k_tile * READ_K + k_start) / 4, g_row_A[m_tile][group] / 4);
                }
            }
        }
        kloop --;
    }
    
    

    vmcnt_only_wait((WARP_N / 32) + A_PREFETCH_COUNT);

if(kloop == k_loop_count - 1 ){
    vmcnt_wait(  ( WARP_N / 32 ) );
}

i = 0;

__builtin_amdgcn_sched_barrier(0);

    

    #pragma unroll
    for(int n_tile = 0; n_tile < WARP_N / 32; n_tile++){
        #pragma unroll
        for(int it = 0 ;it < 2 ; it++){
            
            uint32_t packed_val[2];
            #pragma unroll
            for(int k_tile = 0; k_tile < WARP_K / MFMA_K; k_tile++){

                packed_val[k_tile] = *(uint32_t*)(&(weight_reg_tmp[n_tile ][stage_b_flag][i].i[it * 2 +k_tile])) ;

            }  
            #pragma unroll
            for(int k_tile = 0; k_tile < WARP_K / MFMA_K; k_tile++){
                uint32_t packed_val_first = packed_val[k_tile] & 0xf0f0f0f0;
                uint32_t packed_val_second = (packed_val[k_tile] << 4) &  0xf0f0f0f0;
                B_reg[n_tile * 2 + it][stage_b_flag][i].int2_array[k_tile][0] = *(int*)&packed_val_first;
                B_reg[n_tile * 2 + it][stage_b_flag][i].int2_array[k_tile][1] = *(int*)&packed_val_second;
            } 
            
        }
    }

__builtin_amdgcn_sched_barrier(0);

#pragma unroll
for(int m_tile = 0; m_tile < WARP_M / MFMA_M; m_tile++){
    #pragma unroll
    for(int n_tile = 0; n_tile < WARP_N / 32; n_tile++){
        #pragma unroll
        for(int it = 0 ;it < 2 ; it++){
            #pragma unroll
            for(int k_tile = 0; k_tile < WARP_K / MFMA_K; k_tile++){
                if constexpr (ABC_ORDER) {
                    C_reg[n_loop][m_tile*(WARP_N/MFMA_N) + n_tile * 2 + it] = mmac<Element>(
                                *( vec<Element, 8> *)(&A_reg[m_tile][i].int8t_array[k_tile]), 
                                *( vec<Element, 8> *)(&B_reg[n_tile * 2 + it][stage_b_flag][i].int8t_array[k_tile]), 
                                C_reg[n_loop][m_tile*(WARP_N/MFMA_N) + n_tile * 2 + it]);
                } else {
                    C_reg[n_loop][m_tile*(WARP_N/MFMA_N) + n_tile * 2 + it] = mmac<Element>(
                                *( vec<Element, 8> *)(&B_reg[n_tile * 2 + it][stage_b_flag][i].int8t_array[k_tile]), 
                                *( vec<Element, 8> *)(&A_reg[m_tile][i].int8t_array[k_tile]), 
                                C_reg[n_loop][m_tile*(WARP_N/MFMA_N) + n_tile * 2 + it]);
                }
            }
        }
    }
}

__builtin_amdgcn_sched_barrier(0);

    vmcnt_wait(A_PREFETCH_COUNT);

    if(kloop == k_loop_count - 1 ){
        vmcnt_wait(  0 );
    }
    

i = 1;

__builtin_amdgcn_sched_barrier(0);

    

            
     
    #pragma unroll
    for(int n_tile = 0; n_tile < WARP_N / 32; n_tile++){
        #pragma unroll
        for(int it = 0 ;it < 2 ; it++){
            
            uint32_t packed_val[2];
            #pragma unroll
            for(int k_tile = 0; k_tile < WARP_K / MFMA_K; k_tile++){

                packed_val[k_tile] = *(uint32_t*)(&(weight_reg_tmp[n_tile ][stage_b_flag][i].i[it * 2 +k_tile])) ;

            }  
            #pragma unroll
            for(int k_tile = 0; k_tile < WARP_K / MFMA_K; k_tile++){
                uint32_t packed_val_first = packed_val[k_tile] & 0xf0f0f0f0;
                uint32_t packed_val_second = (packed_val[k_tile] << 4) &  0xf0f0f0f0;
                B_reg[n_tile * 2 + it][stage_b_flag][i].int2_array[k_tile][0] = *(int*)&packed_val_first;
                B_reg[n_tile * 2 + it][stage_b_flag][i].int2_array[k_tile][1] = *(int*)&packed_val_second;
            } 
        }
    }

  

__builtin_amdgcn_sched_barrier(0);

#pragma unroll
for(int m_tile = 0; m_tile < WARP_M / MFMA_M; m_tile++){
    #pragma unroll
    for(int n_tile = 0; n_tile < WARP_N / 32; n_tile++){
        #pragma unroll
        for(int it = 0 ;it < 2 ; it++){
            #pragma unroll
            for(int k_tile = 0; k_tile < WARP_K / MFMA_K; k_tile++){
                if constexpr (ABC_ORDER) {
                    C_reg[n_loop][m_tile*(WARP_N/MFMA_N) + n_tile * 2 + it] = mmac<Element>(
                                *( vec<Element, 8> *)(&A_reg[m_tile][i].int8t_array[k_tile]), 
                                *( vec<Element, 8> *)(&B_reg[n_tile * 2 + it][stage_b_flag][i].int8t_array[k_tile]), 
                                C_reg[n_loop][m_tile*(WARP_N/MFMA_N) + n_tile * 2 + it]);
                } else {
                    C_reg[n_loop][m_tile*(WARP_N/MFMA_N) + n_tile * 2 + it] = mmac<Element>(
                                *( vec<Element, 8> *)(&B_reg[n_tile * 2 + it][stage_b_flag][i].int8t_array[k_tile]), 
                                *( vec<Element, 8> *)(&A_reg[m_tile][i].int8t_array[k_tile]), 
                                C_reg[n_loop][m_tile*(WARP_N/MFMA_N) + n_tile * 2 + it]);
                }
            }
        }
    }
}
__builtin_amdgcn_sched_barrier(0);

__builtin_amdgcn_sched_barrier(0);

    }
else if constexpr (STAGE == 1){
;
}

}
    }

template<
  typename scalar_t,
  typename Element,
  int WARP_NUM,
  int BLOCK_SIZE_M,
  int BLOCK_SIZE_N,
  int BLOCK_SIZE_K,
  int WARP_M,
  int WARP_N,
  int WARP_K,
  int GROUP_N,
  int GROUP_K,
  int STAGES,
  int N_LOOP_NUM = 4,
  bool DIRECT_DWORDX4 = true,
  bool LDS_SWIZZLE = false,
  bool VECTOR_A = false,
  bool QUANT_INT8_G32 = false>
__global__ void __launch_bounds__(WARP_NUM * 64,1) W4A8_I8_PERCHANNEL_MARLIN_HIP_NT_CONTIGUOUS(
  const Element* __restrict__ input,
  const Element* __restrict__ qweight,
  scalar_t* __restrict__ output,
  float* __restrict__ input_scale,
  float* __restrict__ weight_scale,
  const int32_t* __restrict__ m_indices,
  uint32_t size_m,
  uint32_t size_n,
  uint32_t size_k,
  uint32_t stride_asm,
  uint32_t stride_bse,
  uint32_t stride_bsn,
  uint32_t stride_bsk,
  uint32_t num_experts,
  float* __restrict__ output_scale = nullptr
) {
  const int bidx = blockIdx.z;
  const int bidy = blockIdx.y;
  const int block_m_base = bidx * BLOCK_SIZE_M;
  if (block_m_base >= size_m) {
    return;
  }

  const int expert_id = __builtin_amdgcn_readfirstlane(m_indices[block_m_base]);
  if (expert_id < 0 || expert_id >= num_experts) {
    return;
  }
  const bool full_contiguous_block =
      block_m_base + BLOCK_SIZE_M <= size_m &&
      m_indices[block_m_base + BLOCK_SIZE_M - 1] == expert_id;

  constexpr int mfma_m = 16;
  constexpr int mfma_n = 16;
  constexpr int n_loop_num = N_LOOP_NUM;
  int warp_id_vec = threadIdx.x / 64;
  int warp_id = __builtin_amdgcn_readfirstlane(warp_id_vec);
  const int warp_n_id = warp_id % (BLOCK_SIZE_N / WARP_N);
  const int warp_m_id = warp_id / (BLOCK_SIZE_N / WARP_N);
  int lane_id = threadIdx.x & 63;
  int row_id = lane_id % 16;
  int col_id = lane_id / 16;

  extern __shared__ Element smem[];
  Element* input_lds = (Element*)&(smem);
  Element* qweight_lds = input_lds;

  union_vec_opt<Element, WARP_K / 4> A_reg[WARP_M / mfma_m][STAGES];
  union_vec_opt<Element, WARP_K / 4> B_reg[WARP_N / mfma_n][2][STAGES];
  intx4 C_reg[n_loop_num][(WARP_M/16)*(WARP_N/16)] = {0,0,0,0};

  const uint64_t expert_offset = static_cast<uint64_t>(size_n) * size_k / 2 * expert_id;
  const uint64_t qweight_offset = expert_offset + bidy * 32 * BLOCK_SIZE_N * n_loop_num;
  const uint64_t weight_scale_offset = stride_bse * expert_id + bidy * BLOCK_SIZE_N * n_loop_num;
  auto g_qweight = qweight + qweight_offset;
  auto g_weight_scale = weight_scale + weight_scale_offset;

  float b_scale_dwordx4[n_loop_num][8];
  __builtin_amdgcn_sched_barrier(0);
  constexpr int SIZE_K = 0;
  gemm_nt_marlin_prefill_w4a8<
      false, 0, 0, WARP_NUM, BLOCK_SIZE_M, BLOCK_SIZE_N, BLOCK_SIZE_K,
      WARP_M, WARP_N, WARP_K, STAGES, GROUP_N, GROUP_K, SIZE_K, Element,
      scalar_t, N_LOOP_NUM, DIRECT_DWORDX4, LDS_SWIZZLE, VECTOR_A>(
      input, g_qweight, input_lds, qweight_lds, input_scale, g_weight_scale,
      size_m, A_reg, B_reg, C_reg, warp_id, size_k, size_k, stride_asm, 1,
      stride_bse, stride_bsn, stride_bsk, bidx);
  __builtin_amdgcn_sched_barrier(0);

  if constexpr (DIRECT_DWORDX4) {
    #pragma unroll
    for (int n_loop = 0; n_loop < n_loop_num; n_loop++) {
      const int scale_base = weight_scale_offset + BLOCK_SIZE_N * n_loop +
                             warp_n_id * WARP_N + col_id * 8;
      #pragma unroll
      for (int i = 0; i < 8; i++) {
        b_scale_dwordx4[n_loop][i] = weight_scale[scale_base + i];
      }
    }
    vmcnt_wait(0);

    auto store_contiguous_row = [&](int n_loop, int min_tile_m, int row) {
      const float a_scale_value = input_scale[row * stride_asm];
      vec_element_8<scalar_t> packed_store_value;
      const int tile_idx = min_tile_m * (WARP_N / mfma_n);
      #pragma unroll
      for (int reg_id = 0; reg_id < 4; reg_id++) {
        scalar_t store_pair[2];
        #pragma unroll
        for (int pair_id = 0; pair_id < 2; pair_id++) {
          const int acc = C_reg[n_loop][tile_idx + pair_id][reg_id] / 16;
          const float scaled =
              static_cast<float>(acc) * a_scale_value *
              b_scale_dwordx4[n_loop][reg_id * 2 + pair_id];
          store_pair[pair_id] = b32_to_b16<scalar_t>(scaled);
        }
        #pragma unroll
        for (int pair_id = 0; pair_id < 2; pair_id++) {
          packed_store_value.data[reg_id * 2 + pair_id] = store_pair[pair_id];
        }
      }
      const int n_index = bidy * BLOCK_SIZE_N * n_loop_num +
                          BLOCK_SIZE_N * n_loop +
                          warp_n_id * WARP_N + col_id * 8;
      *reinterpret_cast<vec_element_8<scalar_t>*>(
          &output[static_cast<int64_t>(row) * size_n + n_index]) =
          packed_store_value;
    };

    if constexpr (QUANT_INT8_G32) {
      int8_t* out_i8 = reinterpret_cast<int8_t*>(output);
      constexpr int warps_n = BLOCK_SIZE_N / WARP_N;
      const int num_groups = (size_n / (BLOCK_SIZE_N * n_loop_num)) * warps_n;
      #pragma unroll
      for (int min_tile_m = 0; min_tile_m < (WARP_M / mfma_m); min_tile_m++) {
        const int row = block_m_base + warp_m_id * WARP_M + min_tile_m * mfma_m + row_id;
        if (!full_contiguous_block && !(row < size_m && m_indices[row] == expert_id)) {
          continue;
        }
        const float a_scale_value = input_scale[row * stride_asm];
        const int tile_idx = min_tile_m * (WARP_N / mfma_n);
        float local_max = 0.0f;
        #pragma unroll
        for (int n_loop = 0; n_loop < n_loop_num; n_loop++) {
          #pragma unroll
          for (int reg_id = 0; reg_id < 4; reg_id++) {
            #pragma unroll
            for (int pair_id = 0; pair_id < 2; pair_id++) {
              const int acc = C_reg[n_loop][tile_idx + pair_id][reg_id] / 16;
              const float scaled =
                  static_cast<float>(acc) * a_scale_value *
                  b_scale_dwordx4[n_loop][reg_id * 2 + pair_id];
              local_max = fmaxf(local_max, fabsf(scaled));
            }
          }
        }
        local_max = fmaxf(local_max, __shfl_xor(local_max, 16, 64));
        local_max = fmaxf(local_max, __shfl_xor(local_max, 32, 64));
        const float scale = fmaxf(local_max * (1.0f / 127.0f), 1e-8f);
        const float inv_scale = 1.0f / scale;
        #pragma unroll
        for (int n_loop = 0; n_loop < n_loop_num; n_loop++) {
          union { int64_t v; int8_t c[8]; } packed;
          #pragma unroll
          for (int reg_id = 0; reg_id < 4; reg_id++) {
            #pragma unroll
            for (int pair_id = 0; pair_id < 2; pair_id++) {
              const int acc = C_reg[n_loop][tile_idx + pair_id][reg_id] / 16;
              const float scaled =
                  static_cast<float>(acc) * a_scale_value *
                  b_scale_dwordx4[n_loop][reg_id * 2 + pair_id];
              int qi = __float2int_rn(scaled * inv_scale);
              qi = qi < -127 ? -127 : (qi > 127 ? 127 : qi);
              packed.c[reg_id * 2 + pair_id] = static_cast<int8_t>(qi);
            }
          }
          const int n_index = bidy * BLOCK_SIZE_N * n_loop_num +
                              BLOCK_SIZE_N * n_loop +
                              warp_n_id * WARP_N + col_id * 8;
          *reinterpret_cast<int64_t*>(
              &out_i8[static_cast<int64_t>(row) * size_n + n_index]) = packed.v;
        }
        if (col_id == 0) {
          output_scale[static_cast<int64_t>(row) * num_groups +
                       bidy * warps_n + warp_n_id] = scale;
        }
      }
    } else if (full_contiguous_block) {
      #pragma unroll
      for (int n_loop = 0; n_loop < n_loop_num; n_loop++) {
        #pragma unroll
        for (int min_tile_m = 0; min_tile_m < (WARP_M / mfma_m); min_tile_m++) {
          const int row = block_m_base + warp_m_id * WARP_M + min_tile_m * mfma_m + row_id;
          store_contiguous_row(n_loop, min_tile_m, row);
        }
      }
    } else {
      #pragma unroll
      for (int n_loop = 0; n_loop < n_loop_num; n_loop++) {
        #pragma unroll
        for (int min_tile_m = 0; min_tile_m < (WARP_M / mfma_m); min_tile_m++) {
          const int row = block_m_base + warp_m_id * WARP_M + min_tile_m * mfma_m + row_id;
          if (row < size_m && m_indices[row] == expert_id) {
            store_contiguous_row(n_loop, min_tile_m, row);
          }
        }
      }
    }
  }
}

template<int BLOCK_SIZE_M, int BLOCK_SIZE_N, int BLOCK_SIZE_K, int WARP_M, int WARP_N, int WARP_K, int STAGES, typename T, typename T_hidden, int N_LOOP_NUM, bool DIRECT_DWORDX4, bool LDS_SWIZZLE = false, bool VECTOR_A = false, bool QUANT_INT8_G32 = false>
void launch_w4a8_hipc_contiguous_direct(const GemmParams_w4a8_contiguous<T,T_hidden>& params, float* output_scale = nullptr) {
    constexpr int WARP_NUM = (BLOCK_SIZE_M / WARP_M) * (BLOCK_SIZE_N / WARP_N) * (BLOCK_SIZE_K / WARP_K);
    constexpr int GROUP_N = 1;
    constexpr int GROUP_K = 1;
    dim3 blockDim(WARP_NUM * 64, 1, 1);
    dim3 gridDim(1, DIVIDE(params.size_n, BLOCK_SIZE_N * N_LOOP_NUM),
                 DIVIDE(params.size_m, BLOCK_SIZE_M));
    const int shared_mem_size = BLOCK_SIZE_M * WARP_K * 2;
    const hipStream_t stream = at::cuda::getCurrentHIPStream();

    W4A8_I8_PERCHANNEL_MARLIN_HIP_NT_CONTIGUOUS<
        T_hidden, char, WARP_NUM, BLOCK_SIZE_M, BLOCK_SIZE_N, BLOCK_SIZE_K,
        WARP_M, WARP_N, WARP_K, GROUP_N, GROUP_K, STAGES, N_LOOP_NUM,
        DIRECT_DWORDX4, LDS_SWIZZLE, VECTOR_A, QUANT_INT8_G32><<<gridDim, blockDim, shared_mem_size, stream>>>(
        params.ptr_A,
        params.ptr_B0,
        params.ptr_C,
        params.ptr_A_scale,
        params.ptr_B_scale,
        params.m_indices,
        params.size_m,
        params.size_n,
        params.size_k,
        params.stride_asm,
        params.stride_bse,
        params.stride_bsn,
        params.stride_bsk,
        params.num_experts,
        output_scale);
}
namespace megamoe_w4a8 {

constexpr int kW4A8HipcBlockM = 64;
template <typename scalar_t>
void launch_w4a8_hipc_contiguous_prefill(
    const torch::Tensor& input,
    const torch::Tensor& b_qweight,
    torch::Tensor& output,
    const torch::Tensor& a_scale,
    const torch::Tensor& b_scale,
    const torch::Tensor& m_indices,
    int mode) {
  const int size_m = input.size(0);
  const int size_k = input.size(1);
  const int size_n = output.size(1);
  const int stride_asm = a_scale.dim() == 1 ? 1 : a_scale.stride(0);
  const int stride_bsk = b_scale.dim() == 2 ? 1 : b_scale.stride(2);

  GemmParams_w4a8_contiguous<char, scalar_t> params(
      reinterpret_cast<const char*>(input.data_ptr<int8_t>()),
      reinterpret_cast<const char*>(b_qweight.data_ptr<int8_t>()),
      reinterpret_cast<scalar_t*>(output.data_ptr()),
      a_scale.data_ptr<float>(),
      b_scale.data_ptr<float>(),
      m_indices.data_ptr<int32_t>(),
      size_m,
      size_n,
      size_k,
      stride_asm,
      b_scale.stride(0),
      b_scale.stride(1),
      stride_bsk,
      b_qweight.size(0));

  if (mode == 1002) mode = 10644;
  #define W4A8_TILE_CASE(M, NL) \
    case 10000 + (M) * 10 + (NL): \
      launch_w4a8_hipc_contiguous_direct<M, 128, 64, ((M) < 64 ? (M) : 64), 32, 64, 2, char, scalar_t, NL, true>(params); \
      break
  switch (mode) {
    case 50641:
      launch_w4a8_hipc_contiguous_direct<64, 128, 64, 64, 32, 64, 2, char, scalar_t, 1, true, false, true>(params);
      break;
    case 50642:
      launch_w4a8_hipc_contiguous_direct<64, 128, 64, 64, 32, 64, 2, char, scalar_t, 2, true, false, true>(params);
      break;
    case 50644:
      launch_w4a8_hipc_contiguous_direct<64, 128, 64, 64, 32, 64, 2, char, scalar_t, 4, true, false, true>(params);
      break;
    case 51282:
      launch_w4a8_hipc_contiguous_direct<128, 128, 64, 128, 32, 64, 2, char, scalar_t, 2, true, false, true>(params);
      break;
    case 41281:
      launch_w4a8_hipc_contiguous_direct<128, 128, 64, 128, 32, 64, 2, char, scalar_t, 1, true>(params);
      break;
    case 41282:
      launch_w4a8_hipc_contiguous_direct<128, 128, 64, 128, 32, 64, 2, char, scalar_t, 2, true>(params);
      break;
    case 30644:
      launch_w4a8_hipc_contiguous_direct<64, 64, 64, 64, 32, 64, 2, char, scalar_t, 4, true>(params);
      break;
    case 31284:
      launch_w4a8_hipc_contiguous_direct<128, 64, 64, 64, 32, 64, 2, char, scalar_t, 4, true>(params);
      break;
    case 32564:
      launch_w4a8_hipc_contiguous_direct<256, 32, 64, 64, 32, 64, 2, char, scalar_t, 4, true>(params);
      break;
    case 20644:
      launch_w4a8_hipc_contiguous_direct<64, 128, 64, 64, 32, 64, 2, char, scalar_t, 4, true, true>(params);
      break;
    W4A8_TILE_CASE(32, 1);
    W4A8_TILE_CASE(32, 2);
    W4A8_TILE_CASE(32, 4);
    W4A8_TILE_CASE(64, 1);
    W4A8_TILE_CASE(64, 2);
    W4A8_TILE_CASE(64, 4);
    W4A8_TILE_CASE(128, 1);
    W4A8_TILE_CASE(128, 2);
    W4A8_TILE_CASE(128, 4);
    W4A8_TILE_CASE(256, 1);
    W4A8_TILE_CASE(256, 2);
    default: TORCH_CHECK(false, "unsupported W4A8 tile mode: ", mode);
  }
  #undef W4A8_TILE_CASE
}
torch::Tensor m_grouped_marlin_w4a8_gemm_nt_contiguous_hipc(
  torch::Tensor input,
  torch::Tensor b_qweight,
  torch::Tensor output,
  torch::Tensor a_scale,
  torch::Tensor b_scale,
  torch::Tensor m_indices,
  int mode) {

  const at::cuda::OptionalCUDAGuard device_guard(device_of(input));

  TORCH_CHECK(input.is_cuda() && b_qweight.is_cuda() && output.is_cuda() &&
                  a_scale.is_cuda() && b_scale.is_cuda() && m_indices.is_cuda(),
              "m_grouped_marlin_w4a8_gemm_nt_contiguous_hipc expects CUDA tensors");
  TORCH_CHECK(input.scalar_type() == at::ScalarType::Char, "input must be int8");
  TORCH_CHECK(b_qweight.scalar_type() == at::ScalarType::Char,
              "HIPC W4A8 path expects int8 shuffled packed weight");
  TORCH_CHECK(output.scalar_type() == at::ScalarType::BFloat16,
              "output must be bf16");
  TORCH_CHECK(a_scale.scalar_type() == at::ScalarType::Float, "a_scale must be float32");
  TORCH_CHECK(b_scale.scalar_type() == at::ScalarType::Float, "b_scale must be float32");
  TORCH_CHECK(m_indices.scalar_type() == at::ScalarType::Int, "m_indices must be int32");
  TORCH_CHECK(input.dim() == 2, "input must be [M, K]");
  TORCH_CHECK(output.dim() == 2, "output must be [M, N]");
  TORCH_CHECK(a_scale.dim() == 1 || (a_scale.dim() == 2 && a_scale.size(1) == 1),
              "a_scale must be [M] or [M, 1]");
  TORCH_CHECK(b_scale.dim() == 2 || (b_scale.dim() == 3 && b_scale.size(2) == 1),
              "b_scale must be [E, N] or [E, N, 1]");
  TORCH_CHECK(m_indices.dim() == 1, "m_indices must be [M]");
  TORCH_CHECK(input.size(0) == output.size(0) && input.size(0) == a_scale.size(0) &&
                  input.size(0) == m_indices.size(0),
              "M dimension mismatch");
  TORCH_CHECK(output.size(1) == b_scale.size(1), "N dimension mismatch");
  TORCH_CHECK(b_qweight.size(0) == b_scale.size(0), "expert dimension mismatch");
  TORCH_CHECK(input.size(1) > 0 && input.size(1) % 128 == 0, "K must be divisible by 128");
  TORCH_CHECK(output.size(1) > 0 && output.size(1) % 512 == 0, "N must be divisible by 512");
  for (const auto& tensor : {b_qweight, output, a_scale, b_scale, m_indices}) {
    TORCH_CHECK(tensor.device() == input.device(), "all tensors must use the same device");
  }
  TORCH_CHECK(
      b_qweight.numel() == b_qweight.size(0) * output.size(1) * input.size(1) / 2,
      "unexpected HIPC W4A8 b_qweight size");
  TORCH_CHECK(input.is_contiguous() && b_qweight.is_contiguous() && output.is_contiguous() &&
                  a_scale.is_contiguous() && b_scale.is_contiguous() && m_indices.is_contiguous(),
              "all tensors must be contiguous");

  if (input.size(0) == 0) return output;
  if (output.scalar_type() == at::ScalarType::BFloat16) {
    launch_w4a8_hipc_contiguous_prefill<bhalf_t>(
        input, b_qweight, output, a_scale, b_scale, m_indices, mode);
  }
  DG_HIP_CHECK(hipGetLastError());
  return output;
}

torch::Tensor m_grouped_marlin_w4a8_gemm_nt_contiguous_hipc_int8_g32(
  torch::Tensor input,
  torch::Tensor b_qweight,
  torch::Tensor output_i8,
  torch::Tensor output_scales,
  torch::Tensor a_scale,
  torch::Tensor b_scale,
  torch::Tensor m_indices,
  int mode) {

  const at::cuda::OptionalCUDAGuard device_guard(device_of(input));
  TORCH_CHECK(input.is_cuda() && b_qweight.is_cuda() && output_i8.is_cuda() &&
                  output_scales.is_cuda() && a_scale.is_cuda() && b_scale.is_cuda() && m_indices.is_cuda(),
              "gemm_int8_g32 expects CUDA tensors");
  TORCH_CHECK(input.scalar_type() == at::ScalarType::Char && b_qweight.scalar_type() == at::ScalarType::Char);
  TORCH_CHECK(output_i8.scalar_type() == at::ScalarType::Char, "output_i8 must be int8");
  TORCH_CHECK(output_scales.scalar_type() == at::ScalarType::Float, "output_scales must be float32");
  TORCH_CHECK(output_i8.dim() == 2 && output_i8.size(1) % 512 == 0);
  const int num_groups = (output_i8.size(1) / 512) * 4;
  TORCH_CHECK(output_scales.dim() == 2 && output_scales.size(0) == output_i8.size(0) &&
              output_scales.size(1) == num_groups, "output_scales shape mismatch");
  TORCH_CHECK(input.is_contiguous() && b_qweight.is_contiguous() && output_i8.is_contiguous() &&
              output_scales.is_contiguous() && a_scale.is_contiguous() && b_scale.is_contiguous() && m_indices.is_contiguous());

  if (input.size(0) == 0) return output_i8;
  const int size_m = input.size(0);
  const int size_k = input.size(1);
  const int size_n = output_i8.size(1);
  const int stride_asm = a_scale.dim() == 1 ? 1 : a_scale.stride(0);
  const int stride_bsk = b_scale.dim() == 2 ? 1 : b_scale.stride(2);

  GemmParams_w4a8_contiguous<char, bhalf_t> params(
      reinterpret_cast<const char*>(input.data_ptr<int8_t>()),
      reinterpret_cast<const char*>(b_qweight.data_ptr<int8_t>()),
      reinterpret_cast<bhalf_t*>(output_i8.data_ptr<int8_t>()),
      a_scale.data_ptr<float>(),
      b_scale.data_ptr<float>(),
      m_indices.data_ptr<int32_t>(),
      size_m, size_n, size_k,
      stride_asm, b_scale.stride(0), b_scale.stride(1), stride_bsk,
      b_qweight.size(0));

  if (mode == 20644) {
    launch_w4a8_hipc_contiguous_direct<64, 128, 64, 64, 32, 64, 2, char, bhalf_t, 4, true, true, false, true>(
        params, output_scales.data_ptr<float>());
  } else if (mode == 10644 || mode == 1002) {
    launch_w4a8_hipc_contiguous_direct<64, 128, 64, 64, 32, 64, 2, char, bhalf_t, 4, true, false, false, true>(
        params, output_scales.data_ptr<float>());
  } else {
    TORCH_CHECK(false, "gemm_int8_g32 supports mode 10644 / 20644, got ", mode);
  }
  DG_HIP_CHECK(hipGetLastError());
  return output_i8;
}

}
