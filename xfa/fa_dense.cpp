// Dense bf16 FlashAttention for Xe2 (ESIMD + DPAS), head_dim 128. Physical layouts are derived from the DPAS operand registers:
//  Qp [h][qg=L/8][s=8][r=8][dw=8]      A operand (8 rows x 16 dims bf16) of dim-step s: row r contiguous, 64 dwords per tile
//  Kp [h][kb=L/32][t=2][s=8][dw=8][n=16]  B operand of S=QK^T: dword (pair of dims 16s+2dw,+1) of key 16t+n  (128 dwords per tile)
//  Vp [h][kb][ks=2][dn=8][p=8][n=16]   B operand of O+=PV: dword = (V[key 16ks+2p][dim 16dn+n], V[key+1][..]) (128 dwords per tile)
// S accumulators hold keys in the 16 lanes of each row, so P = bf16(S) is directly the A operand of PV (no shuffle).
// usage: fa_dense G H L [check]
#include <sycl/ext/intel/esimd.hpp>
#include <sycl/sycl.hpp>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cmath>
#include <vector>
#include <random>
using namespace sycl;
using namespace sycl::ext::intel::esimd;
namespace xmx = sycl::ext::intel::esimd::xmx;
using PT = xmx::dpas_argument_type;
using bf16 = sycl::ext::oneapi::bfloat16;
constexpr int D = 128;
#ifndef LWG
#define LWG 8
#endif

template <int G>
struct FA {
  const int32_t *Qp, *Kp, *Vp; float *O; int L; float c;
  void operator()(nd_item<1> nit) const SYCL_ESIMD_KERNEL { const id<1> id(nit.get_global_id(0));
    const int NQT = L / (8 * G); const int h = int(id[0]) / NQT; const int qt = int(id[0]) % NQT;
    const int32_t *qp = Qp + (size_t(h) * (L / 8) + size_t(qt) * G) * 8 * 64;
    const int32_t *kp = Kp + size_t(h) * (L / 32) * 2 * 8 * 128;
    const int32_t *vp = Vp + size_t(h) * (L / 32) * 2 * 8 * 128;
    simd<float, 128> Oacc[G][8]; simd<float, 8> m[G]; simd<float, 128> l[G];
#pragma unroll
    for (int g = 0; g < G; g++) {
      m[g] = -INFINITY; l[g] = 0.f;
#pragma unroll
      for (int dn = 0; dn < 8; dn++) Oacc[g][dn] = 0.f;
    }
    for (int kb = 0; kb < L / 32; kb++) {
      simd<float, 128> S[G][2];
#pragma unroll
      for (int g = 0; g < G; g++) { S[g][0] = 0.f; S[g][1] = 0.f; }
#pragma unroll
      for (int s = 0; s < 8; s++) {
        simd<int32_t, 64> a[G];
#pragma unroll
        for (int g = 0; g < G; g++) a[g] = block_load<int32_t, 64>(qp + (g * 8 + s) * 64);
#pragma unroll
        for (int t = 0; t < 2; t++) {
          #ifdef ABL_B
          simd<int32_t, 128> b(kb + s + t);
#else
          simd<int32_t, 128> b = block_load<int32_t, 128>(kp + ((kb * 2 + t) * 8 + s) * 128);
#endif
#pragma unroll
          for (int g = 0; g < G; g++) S[g][t] = xmx::dpas<8, 8, float, float, int32_t, int32_t, PT::bf16, PT::bf16>(S[g][t], b, a[g]);
        }
      }
      simd<int32_t, 64> pa[G][2];
#pragma unroll
      for (int g = 0; g < G; g++) {
#ifdef ABL_SM
        { simd<bf16, 128> b0 = convert<bf16>(S[g][0]), b1 = convert<bf16>(S[g][1]); pa[g][0] = b0.template bit_cast_view<int32_t>(); pa[g][1] = b1.template bit_cast_view<int32_t>(); l[g] += S[g][0]; continue; }
#endif
        simd<float, 128> mx = max(S[g][0], S[g][1]);
        // fold the 16 key lanes of every row down to one value
        simd<float, 64> f1 = max(simd<float, 64>(mx.template bit_cast_view<float, 8, 16>().template select<8, 1, 8, 1>(0, 0)),
                                 simd<float, 64>(mx.template bit_cast_view<float, 8, 16>().template select<8, 1, 8, 1>(0, 8)));
        simd<float, 32> f2 = max(simd<float, 32>(f1.template bit_cast_view<float, 8, 8>().template select<8, 1, 4, 1>(0, 0)),
                                 simd<float, 32>(f1.template bit_cast_view<float, 8, 8>().template select<8, 1, 4, 1>(0, 4)));
        simd<float, 16> f3 = max(simd<float, 16>(f2.template bit_cast_view<float, 8, 4>().template select<8, 1, 2, 1>(0, 0)),
                                 simd<float, 16>(f2.template bit_cast_view<float, 8, 4>().template select<8, 1, 2, 1>(0, 2)));
        simd<float, 8> rm = max(simd<float, 8>(f3.template bit_cast_view<float, 8, 2>().template select<8, 1, 1, 1>(0, 0)),
                                simd<float, 8>(f3.template bit_cast_view<float, 8, 2>().template select<8, 1, 1, 1>(0, 1))) * c;
        simd<float, 8> mn = max(m[g], rm);
        simd<float, 8> alpha = exp2(m[g] - mn);
        m[g] = mn;
        simd<float, 128> mb = mn.template replicate_vs_w_hs<8, 1, 16, 0>(0);
        simd<float, 128> ab = alpha.template replicate_vs_w_hs<8, 1, 16, 0>(0);
        simd<float, 128> p0 = exp2(S[g][0] * c - mb), p1 = exp2(S[g][1] * c - mb);
        l[g] = l[g] * ab + p0 + p1;
#pragma unroll
        for (int dn = 0; dn < 8; dn++) Oacc[g][dn] *= ab;
        simd<bf16, 128> b0 = convert<bf16>(p0), b1 = convert<bf16>(p1);
        pa[g][0] = b0.template bit_cast_view<int32_t>(); pa[g][1] = b1.template bit_cast_view<int32_t>();
      }
#pragma unroll
      for (int ks = 0; ks < 2; ks++)
#pragma unroll
        for (int dn = 0; dn < 8; dn++) {
          #ifdef ABL_B
          simd<int32_t, 128> b(kb + ks + dn);
#else
          simd<int32_t, 128> b = block_load<int32_t, 128>(vp + ((kb * 2 + ks) * 8 + dn) * 128);
#endif
#pragma unroll
          for (int g = 0; g < G; g++) Oacc[g][dn] = xmx::dpas<8, 8, float, float, int32_t, int32_t, PT::bf16, PT::bf16>(Oacc[g][dn], b, pa[g][ks]);
        }
    }
#pragma unroll
    for (int g = 0; g < G; g++) {
      simd<float, 128> ls = l[g];
      simd<float, 64> f1 = ls.template bit_cast_view<float, 8, 16>().template select<8, 1, 8, 1>(0, 0) + ls.template bit_cast_view<float, 8, 16>().template select<8, 1, 8, 1>(0, 8);
      simd<float, 32> f2 = f1.template bit_cast_view<float, 8, 8>().template select<8, 1, 4, 1>(0, 0) + f1.template bit_cast_view<float, 8, 8>().template select<8, 1, 4, 1>(0, 4);
      simd<float, 16> f3 = f2.template bit_cast_view<float, 8, 4>().template select<8, 1, 2, 1>(0, 0) + f2.template bit_cast_view<float, 8, 4>().template select<8, 1, 2, 1>(0, 2);
      simd<float, 8> rl = f3.template bit_cast_view<float, 8, 2>().template select<8, 1, 1, 1>(0, 0) + f3.template bit_cast_view<float, 8, 2>().template select<8, 1, 1, 1>(0, 1);
      simd<float, 8> inv = 1.0f / rl;
      simd<float, 128> ib = inv.template replicate_vs_w_hs<8, 1, 16, 0>(0);
      const size_t row0 = size_t(h) * L + size_t(qt * G + g) * 8;
#pragma unroll
      for (int dn = 0; dn < 8; dn++) {
        simd<float, 128> o = Oacc[g][dn] * ib;
#pragma unroll
        for (int r = 0; r < 8; r++) block_store<float, 16>(O + (row0 + r) * D + dn * 16, o.template select<16, 1>(r * 16));
      }
    }
  }
};


// Software-pipelined variant: the B tiles (16 K tiles then 16 V tiles per 32-key block) are requested NB-1 tiles ahead through a ring of NB register tiles;
// the first V tiles and the first K tiles of the next block are requested before / after the softmax so that the loads stay in flight across it.
template <int G, int NB>
struct FAP {
  const int32_t *Qp, *Kp, *Vp; float *O; int L; float c; int qz;
  inline simd<int32_t, 128> ld(const int32_t *kp, const int32_t *vp, int kb, int i) const {
#ifdef ABL_B
    return simd<int32_t, 128>(kb + i);
#endif
    if (i < 16) { const int s = i >> 1, t = i & 1; return block_load<int32_t, 128>(kp + size_t((kb * 2 + t) * 8 + s) * 128); }
    const int j = i - 16, ks = j >> 3, dn = j & 7; return block_load<int32_t, 128>(vp + size_t((kb * 2 + ks) * 8 + dn) * 128);
  }
  void operator()(nd_item<1> nit) const SYCL_ESIMD_KERNEL { const id<1> id(nit.get_global_id(0));
    const int NQT = L / (8 * G); const int h = int(id[0]) / NQT; const int qt = int(id[0]) % NQT;
    const int32_t *qp = Qp + (size_t(h) * (L / 8) + size_t(qt) * G) * 8 * 64;
    const int32_t *kp = Kp + size_t(h) * (L / 32) * 2 * 8 * 128;
    const int32_t *vp = Vp + size_t(h) * (L / 32) * 2 * 8 * 128;
    simd<float, 128> Oacc[G][8]; simd<float, 8> m[G]; simd<float, 128> l[G];
#pragma unroll
    for (int g = 0; g < G; g++) { m[g] = -INFINITY; l[g] = 0.f;
#pragma unroll
      for (int dn = 0; dn < 8; dn++) Oacc[g][dn] = 0.f; }
    const int nkb = L / 32;
    simd<int32_t, 128> ring[NB];
#pragma unroll
    for (int i = 0; i < NB - 1; i++) ring[i] = ld(kp, vp, 0, i);
    simd<float, 128> S[G][2]; simd<int32_t, 64> pa[G][2]; simd<int32_t, 64> a[G];
    for (int kb = 0; kb < nkb; kb++) {
#pragma unroll
      for (int g = 0; g < G; g++) { S[g][0] = 0.f; S[g][1] = 0.f; }
#pragma unroll
      for (int i = 0; i < 32; i++) {
        { const int j = i + NB - 1; const int kbj = (j >= 32) ? (kb + 1 < nkb ? kb + 1 : kb) : kb; ring[j % NB] = ld(kp, vp, kbj, j & 31); }
        if (i < 16) {
          const int s = i >> 1, t = i & 1;
          if (t == 0) {
#pragma unroll
            for (int g = 0; g < G; g++) 
#ifdef ABL_A
            a[g] = simd<int32_t, 64>(kb + s + g);
#else
            a[g] = block_load<int32_t, 64>(qp + (g * 8 + s) * 64 + kb * qz);
#endif
          }
#pragma unroll
          for (int g = 0; g < G; g++) S[g][t] = xmx::dpas<8, 8, float, float, int32_t, int32_t, PT::bf16, PT::bf16>(S[g][t], ring[i % NB], a[g]);
        } else {
          if (i == 16) {
#pragma unroll
            for (int g = 0; g < G; g++) {
#ifdef ABL_SM
              { simd<bf16, 128> b0 = convert<bf16>(S[g][0]), b1 = convert<bf16>(S[g][1]); pa[g][0] = b0.template bit_cast_view<int32_t>(); pa[g][1] = b1.template bit_cast_view<int32_t>(); l[g] += S[g][0]; continue; }
#endif
              simd<float, 128> mx = max(S[g][0], S[g][1]);
              simd<float, 64> f1 = max(simd<float, 64>(mx.template bit_cast_view<float, 8, 16>().template select<8, 1, 8, 1>(0, 0)), simd<float, 64>(mx.template bit_cast_view<float, 8, 16>().template select<8, 1, 8, 1>(0, 8)));
              simd<float, 32> f2 = max(simd<float, 32>(f1.template bit_cast_view<float, 8, 8>().template select<8, 1, 4, 1>(0, 0)), simd<float, 32>(f1.template bit_cast_view<float, 8, 8>().template select<8, 1, 4, 1>(0, 4)));
              simd<float, 16> f3 = max(simd<float, 16>(f2.template bit_cast_view<float, 8, 4>().template select<8, 1, 2, 1>(0, 0)), simd<float, 16>(f2.template bit_cast_view<float, 8, 4>().template select<8, 1, 2, 1>(0, 2)));
              simd<float, 8> rm = max(simd<float, 8>(f3.template bit_cast_view<float, 8, 2>().template select<8, 1, 1, 1>(0, 0)), simd<float, 8>(f3.template bit_cast_view<float, 8, 2>().template select<8, 1, 1, 1>(0, 1))) * c;
              simd<float, 8> mn = max(m[g], rm); simd<float, 8> alpha = exp2(m[g] - mn); m[g] = mn;
              simd<float, 128> mb = mn.template replicate_vs_w_hs<8, 1, 16, 0>(0), ab = alpha.template replicate_vs_w_hs<8, 1, 16, 0>(0);
              simd<float, 128> p0 = exp2(S[g][0] * c - mb), p1 = exp2(S[g][1] * c - mb);
              l[g] = l[g] * ab + p0 + p1;
#pragma unroll
              for (int dn = 0; dn < 8; dn++) Oacc[g][dn] *= ab;
              simd<bf16, 128> b0 = convert<bf16>(p0), b1 = convert<bf16>(p1);
              pa[g][0] = b0.template bit_cast_view<int32_t>(); pa[g][1] = b1.template bit_cast_view<int32_t>();
            }
          }
          const int jj = i - 16, ks = jj >> 3, dn = jj & 7;
#pragma unroll
          for (int g = 0; g < G; g++) Oacc[g][dn] = xmx::dpas<8, 8, float, float, int32_t, int32_t, PT::bf16, PT::bf16>(Oacc[g][dn], ring[i % NB], pa[g][ks]);
        }
      }
    }
#pragma unroll
    for (int g = 0; g < G; g++) {
      simd<float, 128> ls = l[g];
      simd<float, 64> f1 = ls.template bit_cast_view<float, 8, 16>().template select<8, 1, 8, 1>(0, 0) + ls.template bit_cast_view<float, 8, 16>().template select<8, 1, 8, 1>(0, 8);
      simd<float, 32> f2 = f1.template bit_cast_view<float, 8, 8>().template select<8, 1, 4, 1>(0, 0) + f1.template bit_cast_view<float, 8, 8>().template select<8, 1, 4, 1>(0, 4);
      simd<float, 16> f3 = f2.template bit_cast_view<float, 8, 4>().template select<8, 1, 2, 1>(0, 0) + f2.template bit_cast_view<float, 8, 4>().template select<8, 1, 2, 1>(0, 2);
      simd<float, 8> rl = f3.template bit_cast_view<float, 8, 2>().template select<8, 1, 1, 1>(0, 0) + f3.template bit_cast_view<float, 8, 2>().template select<8, 1, 1, 1>(0, 1);
      simd<float, 128> ib = (1.0f / rl).template replicate_vs_w_hs<8, 1, 16, 0>(0);
      const size_t row0 = size_t(h) * L + size_t(qt * G + g) * 8;
#pragma unroll
      for (int dn = 0; dn < 8; dn++) { simd<float, 128> o = Oacc[g][dn] * ib;
#pragma unroll
        for (int r = 0; r < 8; r++) block_store<float, 16>(O + (row0 + r) * D + dn * 16, o.template select<16, 1>(r * 16)); }
    }
  }
};

// 16-key blocks, G row groups per thread (G=2: 16 query rows share every B tile). Registers: O 64G, S 8G, P 4G, l 8G, ring 8*NB, A 4G.
template <int G, int NB>
struct FAQ {
  const int32_t *Qp, *Kp, *Vp; float *O; int L; float c; int qz;
  inline simd<int32_t, 128> ld(const int32_t *kp, const int32_t *vp, int kb, int i) const {   // kb: 16-key block, i in [0,16): 8 K tiles then 8 V tiles
    return block_load<int32_t, 128>((i < 8 ? kp : vp) + size_t(kb * 8 + (i & 7)) * 128);
  }
  void operator()(nd_item<1> nit) const SYCL_ESIMD_KERNEL { const id<1> id(nit.get_global_id(0));
    const int NQT = L / (8 * G); const int h = int(id[0]) / NQT; const int qt = int(id[0]) % NQT;
    const int32_t *qp = Qp + (size_t(h) * (L / 8) + size_t(qt) * G) * 8 * 64;
    const int32_t *kp = Kp + size_t(h) * (L / 16) * 8 * 128;
    const int32_t *vp = Vp + size_t(h) * (L / 16) * 8 * 128;
    simd<float, 128> Oacc[G][8]; simd<float, 8> m[G]; simd<float, 128> l[G];
#pragma unroll
    for (int g = 0; g < G; g++) { m[g] = -INFINITY; l[g] = 0.f;
#pragma unroll
      for (int dn = 0; dn < 8; dn++) Oacc[g][dn] = 0.f; }
    const int nkb = L / 16;
    simd<int32_t, 128> ring[NB];
#pragma unroll
    for (int i = 0; i < NB - 1; i++) ring[i] = ld(kp, vp, 0, i);
    for (int kb = 0; kb < nkb; kb++) {
      simd<float, 128> S[G]; simd<int32_t, 64> pa[G]; simd<int32_t, 64> a[G];
#pragma unroll
      for (int g = 0; g < G; g++) S[g] = 0.f;
#pragma unroll
      for (int i = 0; i < 16; i++) {
        { const int j = i + NB - 1; const int kbj = (j >= 16) ? (kb + 1 < nkb ? kb + 1 : kb) : kb; ring[j % NB] = ld(kp, vp, kbj, j & 15); }
        if (i < 8) {
#pragma unroll
          for (int g = 0; g < G; g++) a[g] = block_load<int32_t, 64>(qp + (g * 8 + i) * 64 + kb * qz);
#pragma unroll
          for (int g = 0; g < G; g++) S[g] = xmx::dpas<8, 8, float, float, int32_t, int32_t, PT::bf16, PT::bf16>(S[g], ring[i % NB], a[g]);
        } else {
          if (i == 8) {
#pragma unroll
            for (int g = 0; g < G; g++) {
              simd<float, 64> f1 = max(simd<float, 64>(S[g].template bit_cast_view<float, 8, 16>().template select<8, 1, 8, 1>(0, 0)), simd<float, 64>(S[g].template bit_cast_view<float, 8, 16>().template select<8, 1, 8, 1>(0, 8)));
              simd<float, 32> f2 = max(simd<float, 32>(f1.template bit_cast_view<float, 8, 8>().template select<8, 1, 4, 1>(0, 0)), simd<float, 32>(f1.template bit_cast_view<float, 8, 8>().template select<8, 1, 4, 1>(0, 4)));
              simd<float, 16> f3 = max(simd<float, 16>(f2.template bit_cast_view<float, 8, 4>().template select<8, 1, 2, 1>(0, 0)), simd<float, 16>(f2.template bit_cast_view<float, 8, 4>().template select<8, 1, 2, 1>(0, 2)));
              simd<float, 8> rm = max(simd<float, 8>(f3.template bit_cast_view<float, 8, 2>().template select<8, 1, 1, 1>(0, 0)), simd<float, 8>(f3.template bit_cast_view<float, 8, 2>().template select<8, 1, 1, 1>(0, 1))) * c;
              simd<float, 8> mn = max(m[g], rm); simd<float, 8> alpha = exp2(m[g] - mn); m[g] = mn;
              simd<float, 128> ab = alpha.template replicate_vs_w_hs<8, 1, 16, 0>(0);
              simd<float, 128> p0 = exp2(S[g] * c - mn.template replicate_vs_w_hs<8, 1, 16, 0>(0));
              l[g] = l[g] * ab + p0;
#pragma unroll
              for (int dn = 0; dn < 8; dn++) Oacc[g][dn] *= ab;
              simd<bf16, 128> b0 = convert<bf16>(p0);
              pa[g] = b0.template bit_cast_view<int32_t>();
            }
          }
          const int dn = i - 8;
#pragma unroll
          for (int g = 0; g < G; g++) Oacc[g][dn] = xmx::dpas<8, 8, float, float, int32_t, int32_t, PT::bf16, PT::bf16>(Oacc[g][dn], ring[i % NB], pa[g]);
        }
      }
    }
#pragma unroll
    for (int g = 0; g < G; g++) {
      simd<float, 128> ls = l[g];
      simd<float, 64> f1 = ls.template bit_cast_view<float, 8, 16>().template select<8, 1, 8, 1>(0, 0) + ls.template bit_cast_view<float, 8, 16>().template select<8, 1, 8, 1>(0, 8);
      simd<float, 32> f2 = f1.template bit_cast_view<float, 8, 8>().template select<8, 1, 4, 1>(0, 0) + f1.template bit_cast_view<float, 8, 8>().template select<8, 1, 4, 1>(0, 4);
      simd<float, 16> f3 = f2.template bit_cast_view<float, 8, 4>().template select<8, 1, 2, 1>(0, 0) + f2.template bit_cast_view<float, 8, 4>().template select<8, 1, 2, 1>(0, 2);
      simd<float, 8> rl = f3.template bit_cast_view<float, 8, 2>().template select<8, 1, 1, 1>(0, 0) + f3.template bit_cast_view<float, 8, 2>().template select<8, 1, 1, 1>(0, 1);
      simd<float, 128> ib = (1.0f / rl).template replicate_vs_w_hs<8, 1, 16, 0>(0);
      const size_t row0 = size_t(h) * L + size_t(qt * G + g) * 8;
#pragma unroll
      for (int dn = 0; dn < 8; dn++) { simd<float, 128> o = Oacc[g][dn] * ib;
#pragma unroll
        for (int r = 0; r < 8; r++) block_store<float, 16>(O + (row0 + r) * D + dn * 16, o.template select<16, 1>(r * 16)); }
    }
  }
};

// QK in INT8 (s8 x s8 -> s32, K=32 dims per DPAS) + PV in BF16. 16-key blocks. Q int8 A tiles stay resident (16 GRF per row group).
//  Q8p [h][qg][s=4][r=8][dw=8]  (dword = 4 int8 of dims 32s+4dw..)   K8p [h][kb16][s=4][dw=8][n=16]  (dword = 4 int8 of dims 32s+4dw.. of key n)
//  sq [h][L] (row scale * softmax_scale * log2e), sk [h][L] (key scale);  Vp as in the bf16 kernels (kb16 x dn tiles)
template <int G, int NB>
struct FAI {
  const int32_t *Q8p, *K8p, *Vp; const float *sq, *sk; float *O; int L;
  inline simd<int32_t, 128> ld(const int32_t *kp, const int32_t *vp, int kb, int i) const {   // i in [0,12): 4 int8 K tiles then 8 bf16 V tiles
    return i < 4 ? block_load<int32_t, 128>(kp + size_t(kb * 4 + i) * 128) : block_load<int32_t, 128>(vp + size_t(kb * 8 + (i - 4)) * 128);
  }
  void operator()(nd_item<1> nit) const SYCL_ESIMD_KERNEL { const id<1> id(nit.get_global_id(0));
    const int NQT = L / (8 * G); const int h = int(id[0]) / NQT; const int qt = int(id[0]) % NQT;
    const int32_t *qp = Q8p + (size_t(h) * (L / 8) + size_t(qt) * G) * 4 * 64;
    const int32_t *kp = K8p + size_t(h) * (L / 16) * 4 * 128;
    const int32_t *vp = Vp + size_t(h) * (L / 16) * 8 * 128;
    const float *skp = sk + size_t(h) * L;
    simd<int32_t, 64> qa[G][4]; simd<float, 8> sqr[G];
    simd<float, 128> Oacc[G][8]; simd<float, 8> m[G]; simd<float, 128> l[G];
#pragma unroll
    for (int g = 0; g < G; g++) {
      sqr[g] = block_load<float, 8>(sq + size_t(h) * L + size_t(qt * G + g) * 8);
#pragma unroll
      for (int s = 0; s < 4; s++) qa[g][s] = block_load<int32_t, 64>(qp + (g * 4 + s) * 64);
      m[g] = -INFINITY; l[g] = 0.f;
#pragma unroll
      for (int dn = 0; dn < 8; dn++) Oacc[g][dn] = 0.f;
    }
    const int nkb = L / 16;
    simd<int32_t, 128> ring[NB];
#pragma unroll
    for (int i = 0; i < NB - 1; i++) ring[i] = ld(kp, vp, 0, i);
    for (int kb = 0; kb < nkb; kb++) {
      simd<int32_t, 128> S[G]; simd<int32_t, 64> pa[G];
#pragma unroll
      for (int g = 0; g < G; g++) S[g] = 0;
      simd<float, 16> skv = block_load<float, 16>(skp + kb * 16);
#pragma unroll
      for (int i = 0; i < 12; i++) {
        { const int j = i + NB - 1; const int kbj = (j >= 12) ? (kb + 1 < nkb ? kb + 1 : kb) : kb; ring[j % NB] = ld(kp, vp, kbj, j % 12); }
        if (i < 4) {
#pragma unroll
          for (int g = 0; g < G; g++) S[g] = xmx::dpas<8, 8, int32_t, int32_t, int32_t, int32_t, PT::s8, PT::s8>(S[g], ring[i % NB], qa[g][i]);
        } else {
          if (i == 4) {
#pragma unroll
            for (int g = 0; g < G; g++) {
              simd<float, 128> Sf = convert<float>(S[g]);
              Sf = Sf * sqr[g].template replicate_vs_w_hs<8, 1, 16, 0>(0) * skv.template replicate<8>();
              simd<float, 64> f1 = max(simd<float, 64>(Sf.template bit_cast_view<float, 8, 16>().template select<8, 1, 8, 1>(0, 0)), simd<float, 64>(Sf.template bit_cast_view<float, 8, 16>().template select<8, 1, 8, 1>(0, 8)));
              simd<float, 32> f2 = max(simd<float, 32>(f1.template bit_cast_view<float, 8, 8>().template select<8, 1, 4, 1>(0, 0)), simd<float, 32>(f1.template bit_cast_view<float, 8, 8>().template select<8, 1, 4, 1>(0, 4)));
              simd<float, 16> f3 = max(simd<float, 16>(f2.template bit_cast_view<float, 8, 4>().template select<8, 1, 2, 1>(0, 0)), simd<float, 16>(f2.template bit_cast_view<float, 8, 4>().template select<8, 1, 2, 1>(0, 2)));
              simd<float, 8> rm = max(simd<float, 8>(f3.template bit_cast_view<float, 8, 2>().template select<8, 1, 1, 1>(0, 0)), simd<float, 8>(f3.template bit_cast_view<float, 8, 2>().template select<8, 1, 1, 1>(0, 1)));
              simd<float, 8> mn = max(m[g], rm); simd<float, 8> alpha = exp2(m[g] - mn); m[g] = mn;
              simd<float, 128> ab = alpha.template replicate_vs_w_hs<8, 1, 16, 0>(0);
              simd<float, 128> p0 = exp2(Sf - mn.template replicate_vs_w_hs<8, 1, 16, 0>(0));
              l[g] = l[g] * ab + p0;
#pragma unroll
              for (int dn = 0; dn < 8; dn++) Oacc[g][dn] *= ab;
              simd<bf16, 128> b0 = convert<bf16>(p0);
              pa[g] = b0.template bit_cast_view<int32_t>();
            }
          }
          const int dn = i - 4;
#pragma unroll
          for (int g = 0; g < G; g++) Oacc[g][dn] = xmx::dpas<8, 8, float, float, int32_t, int32_t, PT::bf16, PT::bf16>(Oacc[g][dn], ring[i % NB], pa[g]);
        }
      }
    }
#pragma unroll
    for (int g = 0; g < G; g++) {
      simd<float, 128> ls = l[g];
      simd<float, 64> f1 = ls.template bit_cast_view<float, 8, 16>().template select<8, 1, 8, 1>(0, 0) + ls.template bit_cast_view<float, 8, 16>().template select<8, 1, 8, 1>(0, 8);
      simd<float, 32> f2 = f1.template bit_cast_view<float, 8, 8>().template select<8, 1, 4, 1>(0, 0) + f1.template bit_cast_view<float, 8, 8>().template select<8, 1, 4, 1>(0, 4);
      simd<float, 16> f3 = f2.template bit_cast_view<float, 8, 4>().template select<8, 1, 2, 1>(0, 0) + f2.template bit_cast_view<float, 8, 4>().template select<8, 1, 2, 1>(0, 2);
      simd<float, 8> rl = f3.template bit_cast_view<float, 8, 2>().template select<8, 1, 1, 1>(0, 0) + f3.template bit_cast_view<float, 8, 2>().template select<8, 1, 1, 1>(0, 1);
      simd<float, 128> ib = (1.0f / rl).template replicate_vs_w_hs<8, 1, 16, 0>(0);
      const size_t row0 = size_t(h) * L + size_t(qt * G + g) * 8;
#pragma unroll
      for (int dn = 0; dn < 8; dn++) { simd<float, 128> o = Oacc[g][dn] * ib;
#pragma unroll
        for (int r = 0; r < 8; r++) block_store<float, 16>(O + (row0 + r) * D + dn * 16, o.template select<16, 1>(r * 16)); }
    }
  }
};

// Fully INT8 attention: QK s8xs8->s32, PV u8(P, scale 255, dithered rounding) x s8(V, static per-head per-dim scale) -> s32. 32-key blocks.
// Online softmax with LAZY rescale: m (and the s32 O accumulators) are only touched when some row's max grows; p <= 1 always, so P*255 fits u8.
//  K8p [h][kb32][t=2][s=4][dw=8][n=16]   V8p [h][kb32][dn=8][kq=8][n=16]: dword = 4 consecutive keys (32kb+4kq..) of dim 16dn+n   sv [h][128]
static inline simd<float, 8> rowmax8(simd<float, 128> x) {
  simd<float, 64> f1 = max(simd<float, 64>(x.template bit_cast_view<float, 8, 16>().template select<8, 1, 8, 1>(0, 0)), simd<float, 64>(x.template bit_cast_view<float, 8, 16>().template select<8, 1, 8, 1>(0, 8)));
  simd<float, 32> f2 = max(simd<float, 32>(f1.template bit_cast_view<float, 8, 8>().template select<8, 1, 4, 1>(0, 0)), simd<float, 32>(f1.template bit_cast_view<float, 8, 8>().template select<8, 1, 4, 1>(0, 4)));
  simd<float, 16> f3 = max(simd<float, 16>(f2.template bit_cast_view<float, 8, 4>().template select<8, 1, 2, 1>(0, 0)), simd<float, 16>(f2.template bit_cast_view<float, 8, 4>().template select<8, 1, 2, 1>(0, 2)));
  return max(simd<float, 8>(f3.template bit_cast_view<float, 8, 2>().template select<8, 1, 1, 1>(0, 0)), simd<float, 8>(f3.template bit_cast_view<float, 8, 2>().template select<8, 1, 1, 1>(0, 1)));
}
static inline simd<float, 8> rowsum8(simd<float, 128> x) {
  simd<float, 64> f1 = simd<float, 64>(x.template bit_cast_view<float, 8, 16>().template select<8, 1, 8, 1>(0, 0)) + simd<float, 64>(x.template bit_cast_view<float, 8, 16>().template select<8, 1, 8, 1>(0, 8));
  simd<float, 32> f2 = simd<float, 32>(f1.template bit_cast_view<float, 8, 8>().template select<8, 1, 4, 1>(0, 0)) + simd<float, 32>(f1.template bit_cast_view<float, 8, 8>().template select<8, 1, 4, 1>(0, 4));
  simd<float, 16> f3 = simd<float, 16>(f2.template bit_cast_view<float, 8, 4>().template select<8, 1, 2, 1>(0, 0)) + simd<float, 16>(f2.template bit_cast_view<float, 8, 4>().template select<8, 1, 2, 1>(0, 2));
  return simd<float, 8>(f3.template bit_cast_view<float, 8, 2>().template select<8, 1, 1, 1>(0, 0)) + simd<float, 8>(f3.template bit_cast_view<float, 8, 2>().template select<8, 1, 1, 1>(0, 1));
}
template <int G, int NB>
struct FAJ {
  const int32_t *Q8p, *K8p, *V8p; const float *sq, *sk, *sv; float *O; int L; int qz;
  inline simd<int32_t, 128> ld(const int32_t *kp, const int32_t *vp, int kb, int i) const {   // i in [0,16): 8 K tiles (t*4+s), 8 V tiles (dn)
    return i < 8 ? block_load<int32_t, 128>(kp + size_t(kb * 8 + i) * 128) : block_load<int32_t, 128>(vp + size_t(kb * 8 + (i - 8)) * 128);
  }
  void operator()(nd_item<1> nit) const SYCL_ESIMD_KERNEL { const id<1> id(nit.get_global_id(0));
    const int NQT = L / (8 * G); const int h = int(id[0]) / NQT; const int qt = int(id[0]) % NQT;
    const int32_t *qp = Q8p + (size_t(h) * (L / 8) + size_t(qt) * G) * 4 * 64;
    const int32_t *kp = K8p + size_t(h) * (L / 32) * 8 * 128;
    const int32_t *vp = V8p + size_t(h) * (L / 32) * 8 * 128;
    const float *skp = sk + size_t(h) * L;
    simd<float, 8> sqr[G]; simd<float, 8> m[G]; simd<float, 128> l[G]; simd<int32_t, 128> Oacc[G][8];
#ifdef QRES
    simd<int32_t, 64> qres[G][4];
#pragma unroll
    for (int g = 0; g < G; g++)
#pragma unroll
      for (int s = 0; s < 4; s++) qres[g][s] = block_load<int32_t, 64>(qp + (g * 4 + s) * 64);
#endif
    simd<float, 128> dith; { simd<float, 128> idx; for (int i = 0; i < 128; i++) idx[i] = float(i); dith = idx * 0.6180339887f; dith = dith - convert<float>(convert<int32_t>(dith)); }
#pragma unroll
    for (int g = 0; g < G; g++) {
      sqr[g] = block_load<float, 8>(sq + size_t(h) * L + size_t(qt * G + g) * 8); m[g] = -INFINITY; l[g] = 0.f;
#pragma unroll
      for (int dn = 0; dn < 8; dn++) Oacc[g][dn] = 0;
    }
    const int nkb = L / 32;
    simd<int32_t, 128> ring[NB];
#pragma unroll
    for (int i = 0; i < NB - 1; i++) ring[i] = ld(kp, vp, 0, i);
    for (int kb = 0; kb < nkb; kb++) {
      simd<int32_t, 128> S[G][2]; simd<int32_t, 64> pa[G];
#pragma unroll
      for (int g = 0; g < G; g++) { S[g][0] = 0; S[g][1] = 0; }
      simd<float, 16> sk0 = block_load<float, 16>(skp + kb * 32), sk1 = block_load<float, 16>(skp + kb * 32 + 16);
      const float dk = float(kb) * 0.381966011f;
#pragma unroll
      for (int i = 0; i < 16; i++) {
        { const int j = i + NB - 1; const int kbj = (j >= 16) ? (kb + 1 < nkb ? kb + 1 : kb) : kb; ring[j % NB] = ld(kp, vp, kbj, j & 15); }
        if (i < 8) {
          const int t = i >> 2, s = i & 3;
#pragma unroll
          for (int g = 0; g < G; g++) {
#ifdef QRES
            S[g][t] = xmx::dpas<8, 8, int32_t, int32_t, int32_t, int32_t, PT::s8, PT::s8>(S[g][t], ring[i % NB], qres[g][s]);
#else
            simd<int32_t, 64> a = block_load<int32_t, 64>(qp + (g * 4 + s) * 64 + kb * qz);
            S[g][t] = xmx::dpas<8, 8, int32_t, int32_t, int32_t, int32_t, PT::s8, PT::s8>(S[g][t], ring[i % NB], a);
#endif
          }
        } else {
          if (i == 8) {
#pragma unroll
            for (int g = 0; g < G; g++) {
              simd<float, 128> srow = sqr[g].template replicate_vs_w_hs<8, 1, 16, 0>(0);
              simd<float, 128> f0 = convert<float>(S[g][0]) * srow * sk0.template replicate<8>();
              simd<float, 128> f1 = convert<float>(S[g][1]) * srow * sk1.template replicate<8>();
              simd<float, 8> mn = max(m[g], max(rowmax8(f0), rowmax8(f1)));
              if ((mn > m[g]).any()) {                       // rare: a row max grew -> rescale l and the s32 accumulators
                simd<float, 128> ab = exp2(m[g] - mn).template replicate_vs_w_hs<8, 1, 16, 0>(0);
                l[g] = l[g] * ab;
#pragma unroll
                for (int dn = 0; dn < 8; dn++) Oacc[g][dn] = convert<int32_t>(convert<float>(Oacc[g][dn]) * ab);
                m[g] = mn;
              }
              simd<float, 128> mb = m[g].template replicate_vs_w_hs<8, 1, 16, 0>(0);
              simd<float, 128> p0 = exp2(f0 - mb), p1 = exp2(f1 - mb);
              l[g] += p0 + p1;
              simd<float, 128> dd = dith + dk; dd = dd - convert<float>(convert<int32_t>(dd));
              simd<uint8_t, 128> u0 = convert<uint8_t>(p0 * 255.f - 0.5f + dd), u1 = convert<uint8_t>(p1 * 255.f - 0.5f + dd);
              simd<uint8_t, 256> pb;
              auto v2 = pb.template bit_cast_view<uint8_t, 8, 32>();
              v2.template select<8, 1, 16, 1>(0, 0) = u0.template bit_cast_view<uint8_t, 8, 16>();
              v2.template select<8, 1, 16, 1>(0, 16) = u1.template bit_cast_view<uint8_t, 8, 16>();
              pa[g] = pb.template bit_cast_view<int32_t>();
            }
          }
          const int dn = i - 8;
#pragma unroll
          for (int g = 0; g < G; g++) Oacc[g][dn] = xmx::dpas<8, 8, int32_t, int32_t, int32_t, int32_t, PT::s8, PT::u8>(Oacc[g][dn], ring[i % NB], pa[g]);
        }
      }
    }
#pragma unroll
    for (int g = 0; g < G; g++) {
      simd<float, 128> ib = (1.0f / (rowsum8(l[g]) * 255.f)).template replicate_vs_w_hs<8, 1, 16, 0>(0);
      const size_t row0 = size_t(h) * L + size_t(qt * G + g) * 8;
#pragma unroll
      for (int dn = 0; dn < 8; dn++) {
        simd<float, 16> svv = block_load<float, 16>(sv + h * D + dn * 16);
        simd<float, 128> o = convert<float>(Oacc[g][dn]) * ib * svv.template replicate<8>();
#pragma unroll
        for (int r = 0; r < 8; r++) block_store<float, 16>(O + (row0 + r) * D + dn * 16, o.template select<16, 1>(r * 16));
      }
    }
  }
};

static uint16_t f2b(float f) { uint32_t u; memcpy(&u, &f, 4); return uint16_t((u + 0x7fff + ((u >> 16) & 1)) >> 16); }
static float b2f(uint16_t b) { uint32_t u = uint32_t(b) << 16; float f; memcpy(&f, &u, 4); return f; }

int main(int argc, char **argv) {
  int NBv = getenv("NB") ? atoi(getenv("NB")) : 0; int G = atoi(argv[1]), H = atoi(argv[2]), L = atoi(argv[3]); bool check = argc > 4;
  queue q{property::queue::enable_profiling{}};
  printf("device %s\n", q.get_device().get_info<sycl::info::device::name>().c_str());
  std::mt19937 rng(1); std::normal_distribution<float> nd(0.f, 1.f);
  size_t N = size_t(H) * L * D;
  std::vector<uint16_t> Q(N), K(N), V(N);
  for (size_t i = 0; i < N; i++) { Q[i] = f2b(nd(rng)); K[i] = f2b(nd(rng)); V[i] = f2b(nd(rng)); }
  std::vector<uint32_t> Qp(N / 2), Kp(N / 2), Vp(N / 2);
  auto at = [&](std::vector<uint16_t> &x, int h, int row, int d) { return uint32_t(x[(size_t(h) * L + row) * D + d]); };
  for (int h = 0; h < H; h++) {
    for (int qg = 0; qg < L / 8; qg++) for (int s = 0; s < 8; s++) for (int r = 0; r < 8; r++) for (int dw = 0; dw < 8; dw++)
      Qp[((size_t(h) * (L / 8) + qg) * 8 + s) * 64 + r * 8 + dw] = at(Q, h, qg * 8 + r, 16 * s + 2 * dw) | (at(Q, h, qg * 8 + r, 16 * s + 2 * dw + 1) << 16);
    for (int kb = 0; kb < L / 32; kb++) for (int t = 0; t < 2; t++) for (int s = 0; s < 8; s++) for (int dw = 0; dw < 8; dw++) for (int n = 0; n < 16; n++)
      Kp[((((size_t(h) * (L / 32) + kb) * 2 + t) * 8 + s) * 8 + dw) * 16 + n] = at(K, h, kb * 32 + 16 * t + n, 16 * s + 2 * dw) | (at(K, h, kb * 32 + 16 * t + n, 16 * s + 2 * dw + 1) << 16);
    for (int kb = 0; kb < L / 32; kb++) for (int ks = 0; ks < 2; ks++) for (int dn = 0; dn < 8; dn++) for (int p = 0; p < 8; p++) for (int n = 0; n < 16; n++)
      Vp[((((size_t(h) * (L / 32) + kb) * 2 + ks) * 8 + dn) * 8 + p) * 16 + n] = at(V, h, kb * 32 + 16 * ks + 2 * p, 16 * dn + n) | (at(V, h, kb * 32 + 16 * ks + 2 * p + 1, 16 * dn + n) << 16);
  }
  int32_t *dQ = malloc_device<int32_t>(N / 2, q), *dK = malloc_device<int32_t>(N / 2, q), *dV = malloc_device<int32_t>(N / 2, q);
  float *dO = malloc_device<float>(N, q);
  q.memcpy(dQ, Qp.data(), N * 2); q.memcpy(dK, Kp.data(), N * 2); q.memcpy(dV, Vp.data(), N * 2); q.wait();
  float c = 1.0f / sqrtf(float(D)) * 1.4426950408889634f;
  int32_t *dQ8 = nullptr, *dK8 = nullptr, *dV8 = nullptr; float *dsv = nullptr; float *dsq = nullptr, *dsk = nullptr;
  if (getenv("I8") || getenv("J8")) {
    std::vector<int8_t> Q8(N), K8(N); std::vector<float> sqv(size_t(H) * L), skv(size_t(H) * L);
    auto quant = [&](std::vector<uint16_t> &x, std::vector<int8_t> &o, std::vector<float> &sc, float mul) {
      for (int h = 0; h < H; h++) for (int r = 0; r < L; r++) { float mx = 0; for (int d = 0; d < D; d++) mx = std::max(mx, std::fabs(b2f(x[(size_t(h) * L + r) * D + d])));
        float s_ = mx / 127.f; if (s_ == 0) s_ = 1; sc[size_t(h) * L + r] = s_ * mul;
        for (int d = 0; d < D; d++) o[(size_t(h) * L + r) * D + d] = int8_t(std::lrintf(b2f(x[(size_t(h) * L + r) * D + d]) / s_)); } };
    quant(Q, Q8, sqv, c); quant(K, K8, skv, 1.0f);
    std::vector<uint32_t> Q8p(N / 4), K8p(N / 4);
    auto pk = [&](std::vector<int8_t> &x, int h, int row, int d) { uint32_t w = 0; for (int e = 0; e < 4; e++) w |= uint32_t(uint8_t(x[(size_t(h) * L + row) * D + d + e])) << (8 * e); return w; };
    for (int h = 0; h < H; h++) {
      for (int qg = 0; qg < L / 8; qg++) for (int s = 0; s < 4; s++) for (int r = 0; r < 8; r++) for (int dw = 0; dw < 8; dw++)
        Q8p[((size_t(h) * (L / 8) + qg) * 4 + s) * 64 + r * 8 + dw] = pk(Q8, h, qg * 8 + r, 32 * s + 4 * dw);
      for (int kb = 0; kb < L / 16; kb++) for (int s = 0; s < 4; s++) for (int dw = 0; dw < 8; dw++) for (int n = 0; n < 16; n++)
        K8p[((size_t(h) * (L / 16) + kb) * 4 + s) * 128 + dw * 16 + n] = pk(K8, h, kb * 16 + n, 32 * s + 4 * dw);
    }
    if (getenv("J8")) {   // kb32 K layout, V int8
      for (int h = 0; h < H; h++) for (int kb = 0; kb < L / 32; kb++) for (int t = 0; t < 2; t++) for (int s2 = 0; s2 < 4; s2++) for (int dw = 0; dw < 8; dw++) for (int n = 0; n < 16; n++)
        K8p[((size_t(h) * (L / 32) + kb) * 8 + t * 4 + s2) * 128 + dw * 16 + n] = pk(K8, h, kb * 32 + 16 * t + n, 32 * s2 + 4 * dw);
      std::vector<float> svv(size_t(H) * D); std::vector<uint32_t> V8p(N / 4);
      for (int h = 0; h < H; h++) { for (int d = 0; d < D; d++) { float mx = 0; for (int r = 0; r < L; r++) mx = std::max(mx, std::fabs(b2f(V[(size_t(h) * L + r) * D + d]))); svv[size_t(h) * D + d] = mx / 127.f; }
        for (int kb = 0; kb < L / 32; kb++) for (int dn = 0; dn < 8; dn++) for (int kq = 0; kq < 8; kq++) for (int n = 0; n < 16; n++) { uint32_t w = 0;
          for (int e = 0; e < 4; e++) { float x = b2f(V[(size_t(h) * L + kb * 32 + 4 * kq + e) * D + dn * 16 + n]) / svv[size_t(h) * D + dn * 16 + n]; w |= uint32_t(uint8_t(int8_t(std::lrintf(x)))) << (8 * e); }
          V8p[((size_t(h) * (L / 32) + kb) * 8 + dn) * 128 + kq * 16 + n] = w; } }
      dV8 = malloc_device<int32_t>(N / 4, q); dsv = malloc_device<float>(svv.size(), q); q.memcpy(dV8, V8p.data(), N); q.memcpy(dsv, svv.data(), svv.size() * 4);
    }
    dQ8 = malloc_device<int32_t>(N / 4, q); dK8 = malloc_device<int32_t>(N / 4, q); dsq = malloc_device<float>(size_t(H) * L, q); dsk = malloc_device<float>(size_t(H) * L, q);
    q.memcpy(dQ8, Q8p.data(), N); q.memcpy(dK8, K8p.data(), N); q.memcpy(dsq, sqv.data(), sqv.size() * 4); q.memcpy(dsk, skv.data(), skv.size() * 4); q.wait();
  }
  size_t threads = size_t(H) * (L / (8 * G));
  auto launch = [&]() {
    return q.submit([&](handler &cgh) {
#ifdef GRFP
      sycl::ext::oneapi::experimental::properties pp{sycl::ext::intel::experimental::grf_size<GRFP>};
#define PP pp,
#else
#define PP
#endif
      if (getenv("J8")) {
#define FJ(GG,NN) if (G == GG && NBv == NN) { cgh.parallel_for(nd_range<1>(range<1>(threads), range<1>(LWG)), PP FAJ<GG, NN>{dQ8, dK8, dV8, dsq, dsk, dsv, dO, L, 0}); } else
        FJ(1,2) FJ(1,4) FJ(2,2) FJ(2,4) FJ(2,8)
        cgh.parallel_for(nd_range<1>(range<1>(threads), range<1>(LWG)), PP FAJ<1, 8>{dQ8, dK8, dV8, dsq, dsk, dsv, dO, L, 0});
      } else if (getenv("I8")) {
#define FI(GG,NN) if (G == GG && NBv == NN) { cgh.parallel_for(nd_range<1>(range<1>(threads), range<1>(LWG)), PP FAI<GG, NN>{dQ8, dK8, dV, dsq, dsk, dO, L}); } else
        FI(1,2) FI(1,3) FI(1,4) FI(1,6) FI(2,2) FI(2,3) FI(2,4) FI(2,6) FI(4,2) FI(4,3)
        cgh.parallel_for(nd_range<1>(range<1>(threads), range<1>(LWG)), PP FAI<1, 2>{dQ8, dK8, dV, dsq, dsk, dO, L});
      } else if (getenv("Q16")) {
        if (G == 1 && NBv == 8) cgh.parallel_for(nd_range<1>(range<1>(threads), range<1>(LWG)), PP FAQ<1, 8>{dQ, dK, dV, dO, L, c, 0});
        else if (G == 2 && NBv == 2) cgh.parallel_for(nd_range<1>(range<1>(threads), range<1>(LWG)), PP FAQ<2, 2>{dQ, dK, dV, dO, L, c, 0});
        else if (G == 2 && NBv == 4) cgh.parallel_for(nd_range<1>(range<1>(threads), range<1>(LWG)), PP FAQ<2, 4>{dQ, dK, dV, dO, L, c, 0});
        else if (G == 2 && NBv == 8) cgh.parallel_for(nd_range<1>(range<1>(threads), range<1>(LWG)), PP FAQ<2, 8>{dQ, dK, dV, dO, L, c, 0});
        else cgh.parallel_for(nd_range<1>(range<1>(threads), range<1>(LWG)), PP FAQ<4, 2>{dQ, dK, dV, dO, L, c, 0});
      } else if (NBv == 2 && G == 1) cgh.parallel_for(nd_range<1>(range<1>(threads), range<1>(LWG)), PP FAP<1, 2>{dQ, dK, dV, dO, L, c, 0});
      else if (NBv == 3 && G == 1) cgh.parallel_for(nd_range<1>(range<1>(threads), range<1>(LWG)), PP FAP<1, 3>{dQ, dK, dV, dO, L, c, 0});
      else if (NBv == 4 && G == 1) cgh.parallel_for(nd_range<1>(range<1>(threads), range<1>(LWG)), PP FAP<1, 4>{dQ, dK, dV, dO, L, c, 0});
      else if (NBv == 6 && G == 1) cgh.parallel_for(nd_range<1>(range<1>(threads), range<1>(LWG)), PP FAP<1, 6>{dQ, dK, dV, dO, L, c, 0});
      else if (NBv == 8 && G == 1) cgh.parallel_for(nd_range<1>(range<1>(threads), range<1>(LWG)), PP FAP<1, 8>{dQ, dK, dV, dO, L, c, 0});
      else if (NBv == 4 && G == 2) cgh.parallel_for(nd_range<1>(range<1>(threads), range<1>(LWG)), PP FAP<2, 4>{dQ, dK, dV, dO, L, c, 0});
      else if (NBv == 8 && G == 2) cgh.parallel_for(nd_range<1>(range<1>(threads), range<1>(LWG)), PP FAP<2, 8>{dQ, dK, dV, dO, L, c, 0});
      else if (NBv == 2 && G == 2) cgh.parallel_for(nd_range<1>(range<1>(threads), range<1>(LWG)), PP FAP<2, 2>{dQ, dK, dV, dO, L, c, 0});
      else if (NBv == 3 && G == 2) cgh.parallel_for(nd_range<1>(range<1>(threads), range<1>(LWG)), PP FAP<2, 3>{dQ, dK, dV, dO, L, c, 0});
      else if (G == 1) cgh.parallel_for(nd_range<1>(range<1>(threads), range<1>(LWG)), PP FA<1>{dQ, dK, dV, dO, L, c});
      else if (G == 2) cgh.parallel_for(nd_range<1>(range<1>(threads), range<1>(LWG)), PP FA<2>{dQ, dK, dV, dO, L, c});
      else cgh.parallel_for(nd_range<1>(range<1>(threads), range<1>(LWG)), PP FA<4>{dQ, dK, dV, dO, L, c});
    });
  };
  launch().wait();
  double best = 1e9;
  for (int i = 0; i < 5; i++) { auto e = launch(); e.wait(); double t = double(e.get_profiling_info<sycl::info::event_profiling::command_end>() - e.get_profiling_info<sycl::info::event_profiling::command_start>()) * 1e-9; if (t < best) best = t; }
  double fl = 4.0 * double(L) * L * D * H;
  printf("G=%d H=%d L=%d  %.2f ms  %.1f TFLOPS\n", G, H, L, best * 1e3, fl / best * 1e-12);
  if (check) {
    std::vector<float> O(N); q.memcpy(O.data(), dO, N * 4).wait();
    double maxrel = 0; int hh = 0;
    for (int rr : {0, 5, L / 2 + 3, L - 1}) {
      std::vector<double> s(L); double mx = -1e30;
      for (int j = 0; j < L; j++) { double a = 0; for (int d = 0; d < D; d++) a += double(b2f(Q[(size_t(hh) * L + rr) * D + d])) * b2f(K[(size_t(hh) * L + j) * D + d]); s[j] = a / std::sqrt(double(D)); mx = std::max(mx, s[j]); }
      double den = 0; for (int j = 0; j < L; j++) { s[j] = std::exp(s[j] - mx); den += s[j]; }
      double num = 0, err = 0;
      for (int d = 0; d < D; d++) { double o = 0; for (int j = 0; j < L; j++) o += s[j] * b2f(V[(size_t(hh) * L + j) * D + d]); o /= den; err += (o - O[(size_t(hh) * L + rr) * D + d]) * (o - O[(size_t(hh) * L + rr) * D + d]); num += o * o; }
      maxrel = std::max(maxrel, std::sqrt(err / num));
    }
    printf("check (4 rows of head 0): max rel L2 err %.4g\n", maxrel);
  }
}
