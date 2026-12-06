#include "ferminet/ham/hf.hpp"
#include "ferminet/ham/hamiltonian.hpp"
#include "tables_internal.hpp"

#include <algorithm>
#include <array>
#include <cassert>
#include <cmath>
#include <cstring>
#include <deque>
#include <limits>
#include <stdexcept>
#include <vector>

#include "ferminet/core/arena.hpp"
#include "ferminet/core/linalg.hpp"
#include "ferminet/core/tensor.hpp"

namespace ferminet::ham {

namespace {

constexpr double kPi = 3.141592653589793238462643383279502884;
constexpr double kTwoPiPow25 = 34.986836655249725693;  // 2 * pi^(5/2)

struct CartTriplet {
  int lx = 0;
  int ly = 0;
  int lz = 0;
};

std::vector<CartTriplet> make_cart_triplets(int l) {
  std::vector<CartTriplet> out;
  out.reserve(static_cast<std::size_t>((l + 1) * (l + 2) / 2));
  for (int lx = l; lx >= 0; --lx) {
    for (int ly = l - lx; ly >= 0; --ly) {
      out.push_back(CartTriplet{lx, ly, l - lx - ly});
    }
  }
  return out;
}

/// Evaluate Boys function `F_0(T) .. F_{n_max}(T)` (`F_n(T) = \int_0^1 u^{2n} e^{-T u^2} du`) to ~1e-16!
void eval_boys_vec(int n_max, double T, double* F_out) noexcept {
  assert(n_max >= 0);
  if (T <= 1e-15) {
    for (int n = 0; n <= n_max; ++n) {
      F_out[n] = 1.0 / static_cast<double>(2 * n + 1);
    }
    return;
  }

  if (T < 26.0) {
    // Strictly positive series at n = n_max:
    //   F_n(T) = exp(-T) * sum_{k=0}^inf (2T)^k / [(2n+1)(2n+3)...(2n+2k+1)]
    const double exp_mT = std::exp(-T);
    const double two_T = 2.0 * T;
    double term = 1.0 / static_cast<double>(2 * n_max + 1);
    double sum = term;
    for (int k = 1; k < 96; ++k) {
      term *= two_T / static_cast<double>(2 * n_max + 2 * k + 1);
      sum += term;
      if (term <= 1e-17 * sum) break;
    }
    F_out[n_max] = exp_mT * sum;
    // Exact positive-term downward recurrence: F_n(T) = (2*T * F_{n+1}(T) + exp(-T)) / (2*n + 1)
    for (int n = n_max - 1; n >= 0; --n) {
      F_out[n] = (two_T * F_out[n + 1] + exp_mT) / static_cast<double>(2 * n + 1);
    }
    return;
  }

  // Large-T asymptotic / upward recurrence (`2*T >= 52`, zero cancellation for practical l):
  const double sqrt_T = std::sqrt(T);
  F_out[0] = 0.5 * std::sqrt(kPi / T) * std::erf(sqrt_T);
  const double exp_mT = std::exp(-T);
  const double inv_2T = 0.5 / T;
  for (int n = 0; n < n_max; ++n) {
    F_out[n + 1] = (static_cast<double>(2 * n + 1) * F_out[n] - exp_mT) * inv_2T;
  }
}

/// Compute 1D McMurchie-Davidson Hermite expansion table `E[i][j][t]` for `0 <= i <= i_max`,
/// `0 <= j <= j_max`, `0 <= t <= i + j` (`stride_j = j_max + 1`, `stride_t = i_max + j_max + 1`).
struct Hermite1DTable {
  int i_max = 0;
  int j_max = 0;
  int t_stride = 1;
  std::vector<double> data;

  Hermite1DTable(int im, int jm, double a, double b, double Ax, double Bx)
      : i_max(im), j_max(jm), t_stride(im + jm + 1) {
    data.assign(static_cast<std::size_t>((im + 1) * (jm + 1) * t_stride), 0.0);
    const double p = a + b;
    const double inv_2p = 0.5 / p;
    const double mu = (a * b) / p;
    const double Px = (a * Ax + b * Bx) / p;
    const double XPA = Px - Ax;
    const double XPB = Px - Bx;
    const double XAB = Ax - Bx;

    at(0, 0, 0) = std::exp(-mu * XAB * XAB);

    for (int i = 0; i < im; ++i) {
      for (int t = 0; t <= i + 1; ++t) {
        const double t_m1 = (t > 0) ? at(i, 0, t - 1) : 0.0;
        const double t_0  = (t <= i) ? at(i, 0, t) : 0.0;
        const double t_p1 = (t + 1 <= i) ? at(i, 0, t + 1) : 0.0;
        at(i + 1, 0, t) = inv_2p * t_m1 + XPA * t_0 + static_cast<double>(t + 1) * t_p1;
      }
    }

    for (int i = 0; i <= im; ++i) {
      for (int j = 0; j < jm; ++j) {
        for (int t = 0; t <= i + j + 1; ++t) {
          const double t_m1 = (t > 0) ? at(i, j, t - 1) : 0.0;
          const double t_0  = (t <= i + j) ? at(i, j, t) : 0.0;
          const double t_p1 = (t + 1 <= i + j) ? at(i, j, t + 1) : 0.0;
          at(i, j + 1, t) = inv_2p * t_m1 + XPB * t_0 + static_cast<double>(t + 1) * t_p1;
        }
      }
    }
  }

  double& at(int i, int j, int t) noexcept {
    return data[static_cast<std::size_t>((i * (j_max + 1) + j) * t_stride + t)];
  }
  double operator()(int i, int j, int t) const noexcept {
    return data[static_cast<std::size_t>((i * (j_max + 1) + j) * t_stride + t)];
  }
};

/// Build auxiliary 3D Hermite Coulomb tensor `R^{(0)}_{t, u, v}(alpha, V)` for `t + u + v <= L_max`.
struct HermiteCoulombTensor {
  int L = 0;
  int stride = 1;
  std::vector<double> R0;  ///< `[stride * stride * stride]` holding `n = 0` slice

  HermiteCoulombTensor(int L_max, double alpha, double Vx, double Vy, double Vz)
      : L(L_max), stride(L_max + 1) {
    const std::size_t S3 = static_cast<std::size_t>(stride * stride * stride);
    std::vector<double> buf(static_cast<std::size_t>(L + 1) * S3, 0.0);
    auto idx = [&](int n, int t, int u, int v) -> double& {
      return buf[static_cast<std::size_t>(((n * stride + t) * stride + u) * stride + v)];
    };

    double F[32];
    assert(L <= 30);
    const double T = alpha * (Vx * Vx + Vy * Vy + Vz * Vz);
    eval_boys_vec(L, T, F);

    double pow_m2a = 1.0;
    for (int n = 0; n <= L; ++n) {
      idx(n, 0, 0, 0) = pow_m2a * F[n];
      pow_m2a *= (-2.0 * alpha);
    }

    // Recurse upward in total order `m = t + u + v = 1 .. L` across `n = 0 .. L - m`
    for (int t = 0; t <= L; ++t) {
      for (int u = 0; u <= L - t; ++u) {
        for (int v = 0; v <= L - t - u; ++v) {
          const int m = t + u + v;
          if (m == 0) continue;
          for (int n = 0; n <= L - m; ++n) {
            if (t > 0) {
              const double prev = (t > 1) ? static_cast<double>(t - 1) * idx(n + 1, t - 2, u, v) : 0.0;
              idx(n, t, u, v) = prev + Vx * idx(n + 1, t - 1, u, v);
            } else if (u > 0) {
              const double prev = (u > 1) ? static_cast<double>(u - 1) * idx(n + 1, 0, u - 2, v) : 0.0;
              idx(n, 0, u, v) = prev + Vy * idx(n + 1, 0, u - 1, v);
            } else {
              const double prev = (v > 1) ? static_cast<double>(v - 1) * idx(n + 1, 0, 0, v - 2) : 0.0;
              idx(n, 0, 0, v) = prev + Vz * idx(n + 1, 0, 0, v - 1);
            }
          }
        }
      }
    }

    R0.assign(buf.begin(), buf.begin() + static_cast<std::ptrdiff_t>(S3));
  }

  double operator()(int t, int u, int v) const noexcept {
    return R0[static_cast<std::size_t>((t * stride + u) * stride + v)];
  }
};

/// Flattened single-contraction Cartesian/Spherical shell entry for clean 1e & 2e evaluation.
struct FlatContractionShell {
  std::array<double, 3> center{};
  int l = 0;
  std::size_t ao_offset = 0;
  std::size_t n_ang = 0;
  std::size_t n_cart = 0;
  bool cartesian = false;
  const double* c2s = nullptr;             ///< `[n_cart, n_ang]` if `!cartesian`
  std::vector<CartTriplet> triplets;       ///< `[n_cart]`
  std::vector<double> exps;                ///< `[n_prim]`
  std::vector<double> coeffs;              ///< `[n_prim]` (single contraction!)
};

std::vector<FlatContractionShell> expand_contraction_shells(const AOBasis& basis) {
  std::vector<FlatContractionShell> out;
  std::size_t ao_off = 0;
  const bool is_cart = basis.is_cartesian();
  for (const auto& sh : basis.shells()) {
    std::size_t nc = 0, ns = 0;
    const double* c2s = is_cart ? nullptr : detail::raw_cart2sph_sp(sh.l, nc, ns);
    if (is_cart) {
      nc = static_cast<std::size_t>((sh.l + 1) * (sh.l + 2) / 2);
      ns = nc;
    }
    const auto trips = make_cart_triplets(sh.l);
    for (std::size_t ic = 0; ic < sh.n_ctr; ++ic) {
      FlatContractionShell fc;
      fc.center = sh.center;
      fc.l = sh.l;
      fc.ao_offset = ao_off;
      fc.n_ang = ns;
      fc.n_cart = nc;
      fc.cartesian = is_cart;
      fc.c2s = c2s;
      fc.triplets = trips;
      fc.exps = sh.exponents;
      fc.coeffs.resize(sh.n_prim);
      for (std::size_t p = 0; p < sh.n_prim; ++p) {
        fc.coeffs[p] = sh.norm_coeffs[p * sh.n_ctr + ic];
      }
      ao_off += ns;
      out.push_back(std::move(fc));
    }
  }
  return out;
}

void transform_2d_cart_to_ao(const FlatContractionShell& sa,
                             const FlatContractionShell& sb,
                             const double* cart_ab,
                             double* ao_ab) {
  if (sa.cartesian && sb.cartesian) {
    std::memcpy(ao_ab, cart_ab, sa.n_ang * sb.n_ang * sizeof(double));
    return;
  }
  std::vector<double> tmp(sa.n_cart * sb.n_ang, 0.0);
  for (std::size_t ca = 0; ca < sa.n_cart; ++ca) {
    for (std::size_t mb = 0; mb < sb.n_ang; ++mb) {
      double s = 0.0;
      for (std::size_t cb = 0; cb < sb.n_cart; ++cb) {
        s += cart_ab[ca * sb.n_cart + cb] * sb.c2s[cb * sb.n_ang + mb];
      }
      tmp[ca * sb.n_ang + mb] = s;
    }
  }
  for (std::size_t ma = 0; ma < sa.n_ang; ++ma) {
    for (std::size_t mb = 0; mb < sb.n_ang; ++mb) {
      double s = 0.0;
      for (std::size_t ca = 0; ca < sa.n_cart; ++ca) {
        s += sa.c2s[ca * sa.n_ang + ma] * tmp[ca * sb.n_ang + mb];
      }
      ao_ab[ma * sb.n_ang + mb] = s;
    }
  }
}

void compute_1e_integrals(const SystemSpec& sys,
                          const std::vector<FlatContractionShell>& shells,
                          std::size_t n_ao,
                          core::Tensor<double>& S_out,
                          core::Tensor<double>& Hcore_out) {
  S_out.resize({n_ao, n_ao}, true);
  Hcore_out.resize({n_ao, n_ao}, true);

  const std::size_t n_sh = shells.size();
  for (std::size_t ia = 0; ia < n_sh; ++ia) {
    const auto& sa = shells[ia];
    for (std::size_t ib = ia; ib < n_sh; ++ib) {
      const auto& sb = shells[ib];
      const std::size_t nca = sa.n_cart;
      const std::size_t ncb = sb.n_cart;
      std::vector<double> s_cart(nca * ncb, 0.0);
      std::vector<double> h_cart(nca * ncb, 0.0);

      const int Lab = sa.l + sb.l;
      for (std::size_t pa = 0; pa < sa.exps.size(); ++pa) {
        const double a = sa.exps[pa];
        const double ca_w = sa.coeffs[pa];
        for (std::size_t pb = 0; pb < sb.exps.size(); ++pb) {
          const double b = sb.exps[pb];
          const double cab_w = ca_w * sb.coeffs[pb];
          if (cab_w == 0.0) continue;

          const double p = a + b;
          const double sqrt_pi_p = std::sqrt(kPi / p);
          const double Px = (a * sa.center[0] + b * sb.center[0]) / p;
          const double Py = (a * sa.center[1] + b * sb.center[1]) / p;
          const double Pz = (a * sa.center[2] + b * sb.center[2]) / p;

          // Need j_max = sb.l + 2 for 1D kinetic integral!
          const Hermite1DTable Ex(sa.l, sb.l + 2, a, b, sa.center[0], sb.center[0]);
          const Hermite1DTable Ey(sa.l, sb.l + 2, a, b, sa.center[1], sb.center[1]);
          const Hermite1DTable Ez(sa.l, sb.l + 2, a, b, sa.center[2], sb.center[2]);

          auto S1d = [&](const Hermite1DTable& E, int i, int j) -> double {
            return (j < 0) ? 0.0 : E(i, j, 0) * sqrt_pi_p;
          };
          auto T1d = [&](const Hermite1DTable& E, int i, int j) -> double {
            double v = b * static_cast<double>(2 * j + 1) * S1d(E, i, j) -
                       2.0 * b * b * S1d(E, i, j + 2);
            if (j >= 2) {
              v -= 0.5 * static_cast<double>(j * (j - 1)) * S1d(E, i, j - 2);
            }
            return v;
          };

          for (std::size_t idx_a = 0; idx_a < nca; ++idx_a) {
            const auto& ta = sa.triplets[idx_a];
            for (std::size_t idx_b = 0; idx_b < ncb; ++idx_b) {
              const auto& tb = sb.triplets[idx_b];
              const double sx = S1d(Ex, ta.lx, tb.lx);
              const double sy = S1d(Ey, ta.ly, tb.ly);
              const double sz = S1d(Ez, ta.lz, tb.lz);
              const double tx = T1d(Ex, ta.lx, tb.lx);
              const double ty = T1d(Ey, ta.ly, tb.ly);
              const double tz = T1d(Ez, ta.lz, tb.lz);
              s_cart[idx_a * ncb + idx_b] += cab_w * (sx * sy * sz);
              h_cart[idx_a * ncb + idx_b] += cab_w * (tx * sy * sz + sx * ty * sz + sx * sy * tz);
            }
          }

          // Nuclear attraction sum over atoms:
          const int stride_r = Lab + 1;
          std::vector<double> R_sum(static_cast<std::size_t>(stride_r * stride_r * stride_r), 0.0);
          const double v_prefac = -cab_w * (2.0 * kPi / p);
          for (const auto& atom : sys.atoms) {
            if (atom.charge == 0.0) continue;
            const HermiteCoulombTensor Rc(
                Lab, p, Px - atom.coords[0], Py - atom.coords[1], Pz - atom.coords[2]);
            const double w_atom = v_prefac * atom.charge;
            for (std::size_t idx_r = 0; idx_r < R_sum.size(); ++idx_r) {
              R_sum[idx_r] += w_atom * Rc.R0[idx_r];
            }
          }

          for (std::size_t idx_a = 0; idx_a < nca; ++idx_a) {
            const auto& ta = sa.triplets[idx_a];
            for (std::size_t idx_b = 0; idx_b < ncb; ++idx_b) {
              const auto& tb = sb.triplets[idx_b];
              double v_ab = 0.0;
              for (int t = 0; t <= ta.lx + tb.lx; ++t) {
                const double ex = Ex(ta.lx, tb.lx, t);
                for (int u = 0; u <= ta.ly + tb.ly; ++u) {
                  const double exy = ex * Ey(ta.ly, tb.ly, u);
                  for (int v = 0; v <= ta.lz + tb.lz; ++v) {
                    v_ab += exy * Ez(ta.lz, tb.lz, v) *
                            R_sum[static_cast<std::size_t>((t * stride_r + u) * stride_r + v)];
                  }
                }
              }
              h_cart[idx_a * ncb + idx_b] += v_ab;
            }
          }
        }
      }

      std::vector<double> s_ao(sa.n_ang * sb.n_ang, 0.0);
      std::vector<double> h_ao(sa.n_ang * sb.n_ang, 0.0);
      transform_2d_cart_to_ao(sa, sb, s_cart.data(), s_ao.data());
      transform_2d_cart_to_ao(sa, sb, h_cart.data(), h_ao.data());

      for (std::size_t ma = 0; ma < sa.n_ang; ++ma) {
        for (std::size_t mb = 0; mb < sb.n_ang; ++mb) {
          const std::size_t r = sa.ao_offset + ma;
          const std::size_t c = sb.ao_offset + mb;
          S_out(r, c) = s_ao[ma * sb.n_ang + mb];
          S_out(c, r) = s_ao[ma * sb.n_ang + mb];
          Hcore_out(r, c) = h_ao[ma * sb.n_ang + mb];
          Hcore_out(c, r) = h_ao[ma * sb.n_ang + mb];
        }
      }
    }
  }
}

void compute_2e_integrals(const std::vector<FlatContractionShell>& shells,
                          std::size_t n_ao,
                          core::Tensor<double>& eri_out) {
  eri_out.resize({n_ao, n_ao, n_ao, n_ao}, true);
  const std::size_t n_sh = shells.size();

  // Enumerate canonical shell pairs `(ia <= ib)` with pair index `P_idx`
  struct ShellPair {
    std::size_t ia = 0;
    std::size_t ib = 0;
  };
  std::vector<ShellPair> pairs;
  for (std::size_t ia = 0; ia < n_sh; ++ia) {
    for (std::size_t ib = ia; ib < n_sh; ++ib) {
      pairs.push_back(ShellPair{ia, ib});
    }
  }

  // Parallelize across canonical shell-pair quartets `pq_bra <= pq_ket`!
  const std::size_t n_pairs = pairs.size();
#ifdef FERMINET_HAS_OPENMP
#pragma omp parallel for schedule(dynamic)
#endif
  for (std::size_t p_bra = 0; p_bra < n_pairs; ++p_bra) {
    const auto& sa = shells[pairs[p_bra].ia];
    const auto& sb = shells[pairs[p_bra].ib];
    const int Lab = sa.l + sb.l;
    const int str_ab = Lab + 1;
    const std::size_t Sab3 = static_cast<std::size_t>(str_ab * str_ab * str_ab);
    const std::size_t nca = sa.n_cart;
    const std::size_t ncb = sb.n_cart;

    for (std::size_t p_ket = p_bra; p_ket < n_pairs; ++p_ket) {
      const auto& sc = shells[pairs[p_ket].ia];
      const auto& sd = shells[pairs[p_ket].ib];
      const int Lcd = sc.l + sd.l;
      const int Ltot = Lab + Lcd;
      const int str_cd = Lcd + 1;
      const std::size_t Scd3 = static_cast<std::size_t>(str_cd * str_cd * str_cd);
      const std::size_t ncc = sc.n_cart;
      const std::size_t ncd = sd.n_cart;

      std::vector<double> cart_quartet(nca * ncb * ncc * ncd, 0.0);

      // Precompute ket primitive pair Hermite tables once per `(pc, pd)`:
      struct KetPrimPair {
        double q = 0.0;
        double w_cd = 0.0;
        double Qx = 0.0, Qy = 0.0, Qz = 0.0;
        std::vector<double> E_signed_3d;  ///< `[ncc * ncd * Scd3]` `(-1)^(tau+nu+phi) E_x E_y E_z`
      };
      std::vector<KetPrimPair> ket_prims;
      ket_prims.reserve(sc.exps.size() * sd.exps.size());
      for (std::size_t pc = 0; pc < sc.exps.size(); ++pc) {
        const double c_exp = sc.exps[pc];
        for (std::size_t pd = 0; pd < sd.exps.size(); ++pd) {
          const double d_exp = sd.exps[pd];
          const double w_cd = sc.coeffs[pc] * sd.coeffs[pd];
          if (w_cd == 0.0) continue;
          const double q = c_exp + d_exp;
          const double mu_cd = (c_exp * d_exp) / q;
          const double d2_cd =
              (sc.center[0] - sd.center[0]) * (sc.center[0] - sd.center[0]) +
              (sc.center[1] - sd.center[1]) * (sc.center[1] - sd.center[1]) +
              (sc.center[2] - sd.center[2]) * (sc.center[2] - sd.center[2]);
          if (mu_cd * d2_cd > 45.0) continue;

          KetPrimPair kp;
          kp.q = q;
          kp.w_cd = w_cd;
          kp.Qx = (c_exp * sc.center[0] + d_exp * sd.center[0]) / q;
          kp.Qy = (c_exp * sc.center[1] + d_exp * sd.center[1]) / q;
          kp.Qz = (c_exp * sc.center[2] + d_exp * sd.center[2]) / q;

          const Hermite1DTable Ex(sc.l, sd.l, c_exp, d_exp, sc.center[0], sd.center[0]);
          const Hermite1DTable Ey(sc.l, sd.l, c_exp, d_exp, sc.center[1], sd.center[1]);
          const Hermite1DTable Ez(sc.l, sd.l, c_exp, d_exp, sc.center[2], sd.center[2]);

          kp.E_signed_3d.assign(ncc * ncd * Scd3, 0.0);
          for (std::size_t ic = 0; ic < ncc; ++ic) {
            const auto& tc = sc.triplets[ic];
            for (std::size_t id = 0; id < ncd; ++id) {
              const auto& td = sd.triplets[id];
              double* dst = kp.E_signed_3d.data() + (ic * ncd + id) * Scd3;
              for (int tau = 0; tau <= tc.lx + td.lx; ++tau) {
                const double ex = ((tau & 1) ? -1.0 : 1.0) * Ex(tc.lx, td.lx, tau);
                for (int nu = 0; nu <= tc.ly + td.ly; ++nu) {
                  const double exy = ex * ((nu & 1) ? -1.0 : 1.0) * Ey(tc.ly, td.ly, nu);
                  for (int phi = 0; phi <= tc.lz + td.lz; ++phi) {
                    dst[(tau * str_cd + nu) * str_cd + phi] =
                        exy * ((phi & 1) ? -1.0 : 1.0) * Ez(tc.lz, td.lz, phi);
                  }
                }
              }
            }
          }
          ket_prims.push_back(std::move(kp));
        }
      }

      if (ket_prims.empty()) continue;

      std::vector<double> W_ket(ncc * ncd * Sab3, 0.0);
      std::vector<double> E_bra_3d(Sab3, 0.0);

      for (std::size_t pa = 0; pa < sa.exps.size(); ++pa) {
        const double a_exp = sa.exps[pa];
        for (std::size_t pb = 0; pb < sb.exps.size(); ++pb) {
          const double b_exp = sb.exps[pb];
          const double w_ab = sa.coeffs[pa] * sb.coeffs[pb];
          if (w_ab == 0.0) continue;
          const double p = a_exp + b_exp;
          const double mu_ab = (a_exp * b_exp) / p;
          const double d2_ab =
              (sa.center[0] - sb.center[0]) * (sa.center[0] - sb.center[0]) +
              (sa.center[1] - sb.center[1]) * (sa.center[1] - sb.center[1]) +
              (sa.center[2] - sb.center[2]) * (sa.center[2] - sb.center[2]);
          if (mu_ab * d2_ab > 45.0) continue;

          const double Px = (a_exp * sa.center[0] + b_exp * sb.center[0]) / p;
          const double Py = (a_exp * sa.center[1] + b_exp * sb.center[1]) / p;
          const double Pz = (a_exp * sa.center[2] + b_exp * sb.center[2]) / p;

          const Hermite1DTable Ex_ab(sa.l, sb.l, a_exp, b_exp, sa.center[0], sb.center[0]);
          const Hermite1DTable Ey_ab(sa.l, sb.l, a_exp, b_exp, sa.center[1], sb.center[1]);
          const Hermite1DTable Ez_ab(sa.l, sb.l, a_exp, b_exp, sa.center[2], sb.center[2]);

          // Accumulate ket intermediate `W_ket[cd, t, u, v]` across all ket primitive pairs!
          std::fill(W_ket.begin(), W_ket.end(), 0.0);
          for (const auto& kp : ket_prims) {
            const double alpha = (p * kp.q) / (p + kp.q);
            const double prefac =
                (w_ab * kp.w_cd * kTwoPiPow25) / (p * kp.q * std::sqrt(p + kp.q));
            const HermiteCoulombTensor R_pq(
                Ltot, alpha, Px - kp.Qx, Py - kp.Qy, Pz - kp.Qz);

            for (std::size_t cd_i = 0; cd_i < ncc * ncd; ++cd_i) {
              const double* ek = kp.E_signed_3d.data() + cd_i * Scd3;
              double* wk = W_ket.data() + cd_i * Sab3;
              for (int t = 0; t <= Lab; ++t) {
                for (int u = 0; u <= Lab - t; ++u) {
                  for (int v = 0; v <= Lab - t - u; ++v) {
                    double acc = 0.0;
                    for (int tau = 0; tau <= Lcd; ++tau) {
                      for (int nu = 0; nu <= Lcd - tau; ++nu) {
                        for (int phi = 0; phi <= Lcd - tau - nu; ++phi) {
                          acc += ek[(tau * str_cd + nu) * str_cd + phi] *
                                 R_pq(t + tau, u + nu, v + phi);
                        }
                      }
                    }
                    wk[(t * str_ab + u) * str_ab + v] += prefac * acc;
                  }
                }
              }
            }
          }

          // Contract `W_ket` with bra `(ia, ib)` Cartesian Hermite coefficients!
          for (std::size_t ia_c = 0; ia_c < nca; ++ia_c) {
            const auto& ta = sa.triplets[ia_c];
            for (std::size_t ib_c = 0; ib_c < ncb; ++ib_c) {
              const auto& tb = sb.triplets[ib_c];
              std::fill(E_bra_3d.begin(), E_bra_3d.end(), 0.0);
              for (int t = 0; t <= ta.lx + tb.lx; ++t) {
                const double ex = Ex_ab(ta.lx, tb.lx, t);
                for (int u = 0; u <= ta.ly + tb.ly; ++u) {
                  const double exy = ex * Ey_ab(ta.ly, tb.ly, u);
                  for (int v = 0; v <= ta.lz + tb.lz; ++v) {
                    E_bra_3d[static_cast<std::size_t>((t * str_ab + u) * str_ab + v)] =
                        exy * Ez_ab(ta.lz, tb.lz, v);
                  }
                }
              }

              double* q_dst = cart_quartet.data() + (ia_c * ncb + ib_c) * (ncc * ncd);
              for (std::size_t cd_i = 0; cd_i < ncc * ncd; ++cd_i) {
                const double* wk = W_ket.data() + cd_i * Sab3;
                double val = 0.0;
                for (std::size_t idx = 0; idx < Sab3; ++idx) {
                  val += E_bra_3d[idx] * wk[idx];
                }
                q_dst[cd_i] += val;
              }
            }
          }
        }
      }

      // Transform 4-index Cartesian block `[nca, ncb, ncc, ncd]` -> AO block `[na, nb, nc, nd]`
      const std::size_t na = sa.n_ang, nb = sb.n_ang, nc = sc.n_ang, nd = sd.n_ang;
      std::vector<double> ao_quartet(na * nb * nc * nd, 0.0);
      if (sa.cartesian && sb.cartesian && sc.cartesian && sd.cartesian) {
        ao_quartet = std::move(cart_quartet);
      } else {
        std::vector<double> ket_tr(nca * ncb * nc * nd, 0.0);
        for (std::size_t ab_i = 0; ab_i < nca * ncb; ++ab_i) {
          transform_2d_cart_to_ao(
              sc, sd, cart_quartet.data() + ab_i * (ncc * ncd), ket_tr.data() + ab_i * (nc * nd));
        }
        std::vector<double> bra_slice(nca * ncb);
        std::vector<double> bra_ao(na * nb);
        for (std::size_t cd_m = 0; cd_m < nc * nd; ++cd_m) {
          for (std::size_t ab_i = 0; ab_i < nca * ncb; ++ab_i) {
            bra_slice[ab_i] = ket_tr[ab_i * (nc * nd) + cd_m];
          }
          transform_2d_cart_to_ao(sa, sb, bra_slice.data(), bra_ao.data());
          for (std::size_t ab_m = 0; ab_m < na * nb; ++ab_m) {
            ao_quartet[ab_m * (nc * nd) + cd_m] = bra_ao[ab_m];
          }
        }
      }

      // Scatter all 8 permutation symmetries into `eri_out` (disjoint shell-pair orbits -> race-free!)
      for (std::size_t ma = 0; ma < na; ++ma) {
        const std::size_t mu = sa.ao_offset + ma;
        for (std::size_t mb = 0; mb < nb; ++mb) {
          const std::size_t nu = sb.ao_offset + mb;
          for (std::size_t mc = 0; mc < nc; ++mc) {
            const std::size_t lam = sc.ao_offset + mc;
            for (std::size_t md = 0; md < nd; ++md) {
              const std::size_t sig = sd.ao_offset + md;
              const double v = ao_quartet[((ma * nb + mb) * nc + mc) * nd + md];
              eri_out(mu, nu, lam, sig) = v;
              eri_out(nu, mu, lam, sig) = v;
              eri_out(mu, nu, sig, lam) = v;
              eri_out(nu, mu, sig, lam) = v;
              eri_out(lam, sig, mu, nu) = v;
              eri_out(sig, lam, mu, nu) = v;
              eri_out(lam, sig, nu, mu) = v;
              eri_out(sig, lam, nu, mu) = v;
            }
          }
        }
      }
    }
  }
}

/// Pulay DIIS extrapolator supporting single-matrix (RHF/ROHF) or dual-matrix (UHF) Fock histories.
class PulayDIIS {
 public:
  explicit PulayDIIS(std::size_t max_vecs = 8) : max_vecs_(max_vecs) {}

  void push_and_extrapolate(std::vector<double>& fock_flat,
                            const std::vector<double>& err_flat,
                            core::Arena& arena) {
    if (max_vecs_ < 2) return;
    if (focks_.size() >= max_vecs_) {
      focks_.pop_front();
      errs_.pop_front();
    }
    focks_.push_back(fock_flat);
    errs_.push_back(err_flat);

    const std::size_t m = focks_.size();
    if (m < 2) return;

    // Augmented Pulay linear system `[B, -1; -1^T, 0] * [c; lambda] = [0; -1]` (`(m+1) x (m+1)`)
    const std::size_t M1 = m + 1;
    core::ArenaScope scope(arena);
    core::MatrixView<double> A = core::make_arena_matrix<double>(arena, M1, M1, true);
    core::MatrixView<double> A_inv = core::make_arena_matrix<double>(arena, M1, M1, false);
    for (std::size_t i = 0; i < m; ++i) {
      for (std::size_t j = i; j < m; ++j) {
        const double bij = core::linalg::dot(errs_[i].size(), errs_[i].data(), errs_[j].data());
        A(i, j) = bij;
        A(j, i) = bij;
      }
      A(i, m) = -1.0;
      A(m, i) = -1.0;
    }
    A(m, m) = 0.0;

    const auto inv_res = core::linalg::slogdet_and_inv(A, A_inv, &arena);
    if (inv_res.info != 0 || inv_res.sign == 0.0) {
      return;
    }

    // rhs = [0, ..., 0, -1]^T -> c_i = -A_inv(i, m)
    std::fill(fock_flat.begin(), fock_flat.end(), 0.0);
    for (std::size_t i = 0; i < m; ++i) {
      const double ci = -A_inv(i, m);
      for (std::size_t k = 0; k < fock_flat.size(); ++k) {
        fock_flat[k] += ci * focks_[i][k];
      }
    }
  }

 private:
  std::size_t max_vecs_ = 8;
  std::deque<std::vector<double>> focks_;
  std::deque<std::vector<double>> errs_;
};

/// Diagonalize generalized symmetric eigenproblem `F C = S C diag(eps)` given `X = S^{-1/2}` (`[N, n_orth]`).
void solve_roothaan_fock(core::ConstMatrixView F,
                         core::ConstMatrixView X,
                         std::vector<double>& mo_energies_out,
                         core::Tensor<double>& C_out,
                         core::Arena& arena) {
  const std::size_t N = F.rows();
  const std::size_t M = X.cols();
  core::ArenaScope scope(arena);
  core::MatrixView<double> FX = core::make_arena_matrix<double>(arena, N, M, false);
  core::MatrixView<double> Fp = core::make_arena_matrix<double>(arena, M, M, false);
  core::MatrixView<double> Cp = core::make_arena_matrix<double>(arena, M, M, false);

  core::linalg::gemm(F, X, FX, 1.0, 0.0);
  core::linalg::gemm(X, FX, Fp, 1.0, 0.0,
                     core::linalg::Transpose::kTrans, core::linalg::Transpose::kNoTrans);

  mo_energies_out.resize(M);
  core::linalg::eigh_symmetric(Fp, mo_energies_out.data(), Cp, &arena);

  C_out.resize({N, M}, false);
  core::linalg::gemm(X, Cp, C_out.matrix_view(), 1.0, 0.0);
}

void build_density_1spin(core::ConstMatrixView C,
                         std::size_t n_occ,
                         double occ_weight,
                         core::Tensor<double>& P_out) {
  const std::size_t N = C.rows();
  P_out.resize({N, N}, true);
  if (n_occ == 0) return;
  for (std::size_t mu = 0; mu < N; ++mu) {
    for (std::size_t nu = 0; nu < N; ++nu) {
      double acc = 0.0;
      for (std::size_t i = 0; i < n_occ; ++i) {
        acc += C(mu, i) * C(nu, i);
      }
      P_out(mu, nu) = occ_weight * acc;
    }
  }
}

/// Compute `J_{\mu\nu} = \sum_{\lambda\sigma} P^{tot}_{\lambda\sigma} (\mu\nu|\lambda\sigma)` and
/// `K^s_{\mu\nu} = \sum_{\lambda\sigma} P^s_{\lambda\sigma} (\mu\lambda|\nu\sigma)`.
void build_coulomb_and_exchange(const core::Tensor<double>& eri,
                                const core::Tensor<double>& P_alpha,
                                const core::Tensor<double>& P_beta,
                                core::Tensor<double>& J_out,
                                core::Tensor<double>& Ka_out,
                                core::Tensor<double>& Kb_out) {
  const std::size_t N = P_alpha.dim(0);
  J_out.resize({N, N}, true);
  Ka_out.resize({N, N}, true);
  Kb_out.resize({N, N}, true);

  for (std::size_t mu = 0; mu < N; ++mu) {
    for (std::size_t nu = mu; nu < N; ++nu) {
      double j_val = 0.0;
      double ka_val = 0.0;
      double kb_val = 0.0;
      for (std::size_t lam = 0; lam < N; ++lam) {
        for (std::size_t sig = 0; sig < N; ++sig) {
          const double ptot = P_alpha(lam, sig) + P_beta(lam, sig);
          j_val += ptot * eri(mu, nu, lam, sig);
          const double g_ex = eri(mu, lam, nu, sig);
          ka_val += P_alpha(lam, sig) * g_ex;
          kb_val += P_beta(lam, sig) * g_ex;
        }
      }
      J_out(mu, nu) = j_val;  J_out(nu, mu) = j_val;
      Ka_out(mu, nu) = ka_val; Ka_out(nu, mu) = ka_val;
      Kb_out(mu, nu) = kb_val; Kb_out(nu, mu) = kb_val;
    }
  }
}

/// Compute Pulay orbital error matrix `e = X^T * (F * P * S - S * P * F) * X` (`[M, M]`).
double compute_pulay_error(core::ConstMatrixView F,
                           core::ConstMatrixView P,
                           core::ConstMatrixView S,
                           core::ConstMatrixView X,
                           std::vector<double>& err_out,
                           core::Arena& arena) {
  const std::size_t N = F.rows();
  const std::size_t M = X.cols();
  core::ArenaScope scope(arena);
  core::MatrixView<double> FP = core::make_arena_matrix<double>(arena, N, N, false);
  core::MatrixView<double> FPS = core::make_arena_matrix<double>(arena, N, N, false);
  core::MatrixView<double> tmp = core::make_arena_matrix<double>(arena, N, M, false);
  core::MatrixView<double> E_orth = core::make_arena_matrix<double>(arena, M, M, false);

  core::linalg::gemm(F, P, FP, 1.0, 0.0);
  core::linalg::gemm(FP, S, FPS, 1.0, 0.0);
  // FPS - FPS^T (since F, P, S are all symmetric, S*P*F == (F*P*S)^T!)
  for (std::size_t i = 0; i < N; ++i) {
    for (std::size_t j = i; j < N; ++j) {
      const double diff = FPS(i, j) - FPS(j, i);
      FPS(i, j) = diff;
      FPS(j, i) = -diff;
    }
  }
  core::linalg::gemm(FPS, X, tmp, 1.0, 0.0);
  core::linalg::gemm(X, tmp, E_orth, 1.0, 0.0,
                     core::linalg::Transpose::kTrans, core::linalg::Transpose::kNoTrans);

  err_out.assign(E_orth.data(), E_orth.data() + M * M);
  return std::sqrt(core::linalg::dot(err_out.size(), err_out.data(), err_out.data()) /
                   static_cast<double>(std::max<std::size_t>(1, M * M)));
}

}  // namespace

HartreeFockResult run_hartree_fock(const SystemSpec& sys,
                                   const AOBasis& basis,
                                   const HartreeFockOptions& opts) {
  const std::size_t N = basis.num_ao();
  const std::size_t n_up_orig = static_cast<std::size_t>(sys.nspins[0]);
  const std::size_t n_dn_orig = static_cast<std::size_t>(sys.nspins[1]);
  if (N == 0) {
    throw std::invalid_argument("run_hartree_fock: basis has 0 AOs");
  }
  if (n_up_orig > N || n_dn_orig > N) {
    throw std::invalid_argument("run_hartree_fock: more electrons in a spin channel than AOs");
  }

  core::Arena arena(8ULL << 20);
  const auto flat_shells = expand_contraction_shells(basis);

  core::Tensor<double> S, Hcore, eri;
  compute_1e_integrals(sys, flat_shells, N, S, Hcore);
  compute_2e_integrals(flat_shells, N, eri);
  const double e_nuc = potential_nuclear_nuclear_obc(sys);

  // Canonical symmetric orthogonalizer `X = U * diag(s^{-1/2})` retaining `s_k >= 1e-8`
  core::Tensor<double> S_vecs({N, N});
  std::vector<double> S_vals(N);
  core::linalg::eigh_symmetric(S.matrix_view(), S_vals.data(), S_vecs.matrix_view(), &arena);

  std::vector<std::size_t> kept;
  for (std::size_t k = 0; k < N; ++k) {
    if (S_vals[k] >= 1e-8) kept.push_back(k);
  }
  const std::size_t M = kept.size();
  if (n_up_orig > M || n_dn_orig > M) {
    throw std::runtime_error("run_hartree_fock: basis linearly dependent below electron count");
  }

  core::Tensor<double> X({N, M}, true);
  core::Tensor<double> X_inv({M, N}, true);  // X_inv = diag(sqrt(s)) * U^T so X_inv * C = C_orth!
  for (std::size_t j = 0; j < M; ++j) {
    const std::size_t col = kept[j];
    const double inv_s = 1.0 / std::sqrt(S_vals[col]);
    const double sq_s = std::sqrt(S_vals[col]);
    for (std::size_t r = 0; r < N; ++r) {
      X(r, j) = S_vecs(r, col) * inv_s;
      X_inv(j, r) = S_vecs(r, col) * sq_s;
    }
  }

  HartreeFockResult res;
  res.spec.system = sys;
  res.spec.basis = basis;
  res.spec.num_dets = 1;
  res.spec.num_states = 1;

  // Case 0: Zero electrons
  if (n_up_orig + n_dn_orig == 0) {
    solve_roothaan_fock(Hcore.matrix_view(), X.matrix_view(), res.mo_energy_alpha,
                        res.spec.mo_coeff_alpha, arena);
    res.mo_energy_beta = res.mo_energy_alpha;
    res.spec.mo_coeff_beta = res.spec.mo_coeff_alpha;
    res.spec.restricted = opts.restricted;
    res.energy = e_nuc;
    res.converged = true;
    return res;
  }

  // ===========================================================================
  // Case 1: Closed-Shell RHF (`opts.restricted && n_alpha == n_beta`)
  // ===========================================================================
  if (opts.restricted && n_up_orig == n_dn_orig) {
    res.spec.restricted = true;
    const std::size_t n_occ = n_up_orig;

    core::Tensor<double> C, P_half, J, Ka, Kb, F({N, N});
    solve_roothaan_fock(Hcore.matrix_view(), X.matrix_view(), res.mo_energy_alpha, C, arena);
    build_density_1spin(C.matrix_view(), n_occ, 1.0, P_half);

    PulayDIIS diis(opts.use_diis ? static_cast<std::size_t>(std::max(0, opts.diis_max_subspace)) : 0);
    double prev_e = std::numeric_limits<double>::infinity();
    std::vector<double> prev_f_flat;

    for (int it = 1; it <= opts.max_iter; ++it) {
      build_coulomb_and_exchange(eri, P_half, P_half, J, Ka, Kb);
      double e_elec = 0.0;
      for (std::size_t i = 0; i < N * N; ++i) {
        F.data()[i] = Hcore.data()[i] + J.data()[i] - Ka.data()[i];
        e_elec += P_half.data()[i] * (Hcore.data()[i] + F.data()[i]);
      }
      const double e_tot = e_elec + e_nuc;

      std::vector<double> err_vec;
      const double grad_rms = compute_pulay_error(
          F.matrix_view(), P_half.matrix_view(), S.matrix_view(), X.matrix_view(), err_vec, arena);

      res.energy = e_tot;
      res.iterations = it;
      if (it > 1 && std::abs(e_tot - prev_e) < opts.conv_tol && grad_rms < opts.conv_tol) {
        solve_roothaan_fock(F.matrix_view(), X.matrix_view(), res.mo_energy_alpha, C, arena);
        res.converged = true;
        break;
      }
      prev_e = e_tot;

      std::vector<double> f_flat(F.data(), F.data() + N * N);
      if (opts.use_diis) {
        diis.push_and_extrapolate(f_flat, err_vec, arena);
      } else if (!prev_f_flat.empty()) {
        for (std::size_t i = 0; i < N * N; ++i) f_flat[i] = 0.8 * f_flat[i] + 0.2 * prev_f_flat[i];
      }
      prev_f_flat = f_flat;
      std::memcpy(F.data(), f_flat.data(), N * N * sizeof(double));

      solve_roothaan_fock(F.matrix_view(), X.matrix_view(), res.mo_energy_alpha, C, arena);
      build_density_1spin(C.matrix_view(), n_occ, 1.0, P_half);
    }

    res.mo_energy_beta = res.mo_energy_alpha;
    res.spec.mo_coeff_alpha = C;
    res.spec.mo_coeff_beta = C;
    return res;
  }

  // ===========================================================================
  // Case 2: Open-Shell Canonical ROHF (`opts.restricted && n_alpha != n_beta`)
  // ===========================================================================
  if (opts.restricted && n_up_orig != n_dn_orig) {
    res.spec.restricted = true;
    const bool swapped = (n_dn_orig > n_up_orig);
    const std::size_t n_high = std::max(n_up_orig, n_dn_orig);
    const std::size_t n_low = std::min(n_up_orig, n_dn_orig);

    core::Tensor<double> C, Pa, Pb, J, Ka, Kb, Fa({N, N}), Fb({N, N}), Feff_ao({N, N});
    solve_roothaan_fock(Hcore.matrix_view(), X.matrix_view(), res.mo_energy_alpha, C, arena);
    build_density_1spin(C.matrix_view(), n_high, 1.0, Pa);
    build_density_1spin(C.matrix_view(), n_low, 1.0, Pb);

    PulayDIIS diis(opts.use_diis ? static_cast<std::size_t>(std::max(0, opts.diis_max_subspace)) : 0);
    double prev_e = std::numeric_limits<double>::infinity();

    for (int it = 1; it <= opts.max_iter; ++it) {
      build_coulomb_and_exchange(eri, Pa, Pb, J, Ka, Kb);
      double e_elec = 0.0;
      for (std::size_t i = 0; i < N * N; ++i) {
        Fa.data()[i] = Hcore.data()[i] + J.data()[i] - Ka.data()[i];
        Fb.data()[i] = Hcore.data()[i] + J.data()[i] - Kb.data()[i];
        e_elec += 0.5 * ((Pa.data()[i] + Pb.data()[i]) * Hcore.data()[i] +
                         Pa.data()[i] * Fa.data()[i] + Pb.data()[i] * Fb.data()[i]);
      }
      const double e_tot = e_elec + e_nuc;

      // Roothaan canonical Guest-Saunders effective Fock in MO basis `C`:
      core::ArenaScope iter_scope(arena);
      core::MatrixView<double> tmp_nm = core::make_arena_matrix<double>(arena, N, M, false);
      core::MatrixView<double> Fa_mo = core::make_arena_matrix<double>(arena, M, M, false);
      core::MatrixView<double> Fb_mo = core::make_arena_matrix<double>(arena, M, M, false);
      core::MatrixView<double> Feff_mo = core::make_arena_matrix<double>(arena, M, M, false);
      core::MatrixView<double> Err_mo = core::make_arena_matrix<double>(arena, M, M, true);

      core::linalg::gemm(Fa.matrix_view(), C.matrix_view(), tmp_nm, 1.0, 0.0);
      core::linalg::gemm(C.matrix_view(), tmp_nm, Fa_mo, 1.0, 0.0,
                         core::linalg::Transpose::kTrans, core::linalg::Transpose::kNoTrans);
      core::linalg::gemm(Fb.matrix_view(), C.matrix_view(), tmp_nm, 1.0, 0.0);
      core::linalg::gemm(C.matrix_view(), tmp_nm, Fb_mo, 1.0, 0.0,
                         core::linalg::Transpose::kTrans, core::linalg::Transpose::kNoTrans);

      auto subspace_of = [&](std::size_t p) -> int {
        if (p < n_low) return 0;   // closed (doubly occupied)
        if (p < n_high) return 1;  // open (singly occupied)
        return 2;                  // virtual
      };

      for (std::size_t p = 0; p < M; ++p) {
        const int sp_p = subspace_of(p);
        for (std::size_t q = p; q < M; ++q) {
          const int sp_q = subspace_of(q);
          double val = 0.5 * (Fa_mo(p, q) + Fb_mo(p, q));
          if (sp_p == 0 && sp_q == 1) {
            val = Fb_mo(p, q);
          } else if (sp_p == 1 && sp_q == 2) {
            val = Fa_mo(p, q);
          } else if (sp_p == 0 && sp_q == 2) {
            val = 0.5 * (Fa_mo(p, q) + Fb_mo(p, q));
          }
          Feff_mo(p, q) = val;
          Feff_mo(q, p) = val;
          if (sp_p != sp_q) {
            Err_mo(p, q) = val;
            Err_mo(q, p) = -val;
          }
        }
      }

      // Map `Feff_mo` back to AO basis `Feff_ao = S * C * Feff_mo * C^T * S`, and `Err_mo` to X-orth basis!
      core::MatrixView<double> SC = core::make_arena_matrix<double>(arena, N, M, false);
      core::linalg::gemm(S.matrix_view(), C.matrix_view(), SC, 1.0, 0.0);
      core::linalg::gemm(SC, Feff_mo, tmp_nm, 1.0, 0.0);
      core::linalg::gemm(tmp_nm, SC, Feff_ao.matrix_view(), 1.0, 0.0,
                         core::linalg::Transpose::kNoTrans, core::linalg::Transpose::kTrans);

      core::MatrixView<double> U_orth = core::make_arena_matrix<double>(arena, M, M, false);
      core::MatrixView<double> U_tmp = core::make_arena_matrix<double>(arena, M, M, false);
      core::MatrixView<double> Err_orth = core::make_arena_matrix<double>(arena, M, M, false);
      core::linalg::gemm(X_inv.matrix_view(), C.matrix_view(), U_orth, 1.0, 0.0);
      core::linalg::gemm(U_orth, Err_mo, U_tmp, 1.0, 0.0);
      core::linalg::gemm(U_tmp, U_orth, Err_orth, 1.0, 0.0,
                         core::linalg::Transpose::kNoTrans, core::linalg::Transpose::kTrans);

      std::vector<double> err_vec(Err_orth.data(), Err_orth.data() + M * M);
      const double grad_rms = std::sqrt(
          core::linalg::dot(err_vec.size(), err_vec.data(), err_vec.data()) /
          static_cast<double>(std::max<std::size_t>(1, M * M)));

      res.energy = e_tot;
      res.iterations = it;
      if (it > 1 && std::abs(e_tot - prev_e) < opts.conv_tol && grad_rms < opts.conv_tol) {
        solve_roothaan_fock(Feff_ao.matrix_view(), X.matrix_view(), res.mo_energy_alpha, C, arena);
        res.converged = true;
        break;
      }
      prev_e = e_tot;

      std::vector<double> f_flat(Feff_ao.data(), Feff_ao.data() + N * N);
      if (opts.use_diis) {
        diis.push_and_extrapolate(f_flat, err_vec, arena);
      }
      std::memcpy(Feff_ao.data(), f_flat.data(), N * N * sizeof(double));

      solve_roothaan_fock(Feff_ao.matrix_view(), X.matrix_view(), res.mo_energy_alpha, C, arena);
      build_density_1spin(C.matrix_view(), n_high, 1.0, Pa);
      build_density_1spin(C.matrix_view(), n_low, 1.0, Pb);
    }

    res.mo_energy_beta = res.mo_energy_alpha;
    res.spec.mo_coeff_alpha = C;
    res.spec.mo_coeff_beta = C;
    (void)swapped;
    return res;
  }

  // ===========================================================================
  // Case 3: Unrestricted Hartree-Fock (`!opts.restricted`)
  // ===========================================================================
  res.spec.restricted = false;
  core::Tensor<double> Ca, Cb, Pa, Pb, J, Ka, Kb, Fa({N, N}), Fb({N, N});
  solve_roothaan_fock(Hcore.matrix_view(), X.matrix_view(), res.mo_energy_alpha, Ca, arena);
  Cb = Ca;
  res.mo_energy_beta = res.mo_energy_alpha;

  build_density_1spin(Ca.matrix_view(), n_up_orig, 1.0, Pa);
  build_density_1spin(Cb.matrix_view(), n_dn_orig, 1.0, Pb);

  PulayDIIS diis_uhf(opts.use_diis ? static_cast<std::size_t>(std::max(0, opts.diis_max_subspace)) : 0);
  double prev_e = std::numeric_limits<double>::infinity();

  for (int it = 1; it <= opts.max_iter; ++it) {
    build_coulomb_and_exchange(eri, Pa, Pb, J, Ka, Kb);
    double e_elec = 0.0;
    for (std::size_t i = 0; i < N * N; ++i) {
      Fa.data()[i] = Hcore.data()[i] + J.data()[i] - Ka.data()[i];
      Fb.data()[i] = Hcore.data()[i] + J.data()[i] - Kb.data()[i];
      e_elec += 0.5 * ((Pa.data()[i] + Pb.data()[i]) * Hcore.data()[i] +
                       Pa.data()[i] * Fa.data()[i] + Pb.data()[i] * Fb.data()[i]);
    }
    const double e_tot = e_elec + e_nuc;

    std::vector<double> erra, errb;
    const double ga = compute_pulay_error(
        Fa.matrix_view(), Pa.matrix_view(), S.matrix_view(), X.matrix_view(), erra, arena);
    const double gb = compute_pulay_error(
        Fb.matrix_view(), Pb.matrix_view(), S.matrix_view(), X.matrix_view(), errb, arena);
    const double grad_rms = std::max(ga, gb);

    res.energy = e_tot;
    res.iterations = it;
    if (it > 1 && std::abs(e_tot - prev_e) < opts.conv_tol && grad_rms < opts.conv_tol) {
      solve_roothaan_fock(Fa.matrix_view(), X.matrix_view(), res.mo_energy_alpha, Ca, arena);
      solve_roothaan_fock(Fb.matrix_view(), X.matrix_view(), res.mo_energy_beta, Cb, arena);
      res.converged = true;
      break;
    }
    prev_e = e_tot;

    std::vector<double> fab_flat(2 * N * N);
    std::memcpy(fab_flat.data(), Fa.data(), N * N * sizeof(double));
    std::memcpy(fab_flat.data() + N * N, Fb.data(), N * N * sizeof(double));
    std::vector<double> err_joint;
    err_joint.reserve(erra.size() + errb.size());
    err_joint.insert(err_joint.end(), erra.begin(), erra.end());
    err_joint.insert(err_joint.end(), errb.begin(), errb.end());

    if (opts.use_diis) {
      diis_uhf.push_and_extrapolate(fab_flat, err_joint, arena);
    }
    std::memcpy(Fa.data(), fab_flat.data(), N * N * sizeof(double));
    std::memcpy(Fb.data(), fab_flat.data() + N * N, N * N * sizeof(double));

    solve_roothaan_fock(Fa.matrix_view(), X.matrix_view(), res.mo_energy_alpha, Ca, arena);
    solve_roothaan_fock(Fb.matrix_view(), X.matrix_view(), res.mo_energy_beta, Cb, arena);
    build_density_1spin(Ca.matrix_view(), n_up_orig, 1.0, Pa);
    build_density_1spin(Cb.matrix_view(), n_dn_orig, 1.0, Pb);
  }

  res.spec.mo_coeff_alpha = Ca;
  res.spec.mo_coeff_beta = Cb;
  return res;
}

}  // namespace ferminet::ham
