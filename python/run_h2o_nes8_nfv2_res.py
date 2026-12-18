#!/usr/bin/env python3
"""Production H2O 8-State NES-VMC Runner: NodusFormer v2 (S1_dv64) + RES(H=1).

Configuration:
  - System     : H2O (QUESTDB water.xyz geometry, 10 electrons (5, 5), S = 8 states)
  - Reference  : PySCF SA8-CASSCF(8e, 10o) / aug-cc-pVDZ (exact QUESTDB lowest-7 ordering + 1 buffer root)
  - Ansatz     : NodusFormer v2 S1_dv64 (4L, d_g=48, 4H*16d, qk=16, 16 dets/state -> k_tot=128,
                 R=32, dense_v + Wo, core_resolved RBF, L0 residual, MB-Jastrow(48), neural pair Jastrow(48),
                 simple_ee, isotropic envelope sigma_min=0.05)
  - Method     : 8-state NES-VMC (meta-determinant total ansatz, optim.objective="vmc")
  - Optimizer  : RES(H=1, r=128, K=2, CK-EKFAC), lr=0.05, delay=10000, EMA=0.999
  - Schedule   : pretrain 10,000 iters + VMC train 100,000 steps (B=4096, FP32)
  - Evaluation : Periodic & final full 8x8 energy-matrix diagonalization E[Psi^{-1} H Psi] with jackknife SEs
"""
from __future__ import annotations

import os

# Prevent 208-thread OpenMP/OpenBLAS oversubscription thrashing in PySCF on large containers
os.environ.setdefault("OMP_NUM_THREADS", "4")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "4")
os.environ.setdefault("MKL_NUM_THREADS", "4")

import argparse
import csv
import gc
import json
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
from pyscf import fci, gto, mcscf, scf, symm

# Auto-discover compiled `ferminet_cpp` extension relative to repo root
_REPO_ROOT = Path(__file__).resolve().parents[1]
_BUILD_PY_DIR = _REPO_ROOT / "build_cuda" / "python"
if _BUILD_PY_DIR.is_dir() and str(_BUILD_PY_DIR) not in sys.path:
    sys.path.insert(0, str(_BUILD_PY_DIR))

import ferminet_cpp as fc

HA2EV = 27.211386245988

# Exact QUESTDB Water geometry (Angstrom, water.xyz)
H2O_QUESTDB_XYZ = """
O  0.00000000  0.00000000 -0.06990253
H  0.00000000  0.75753211  0.51843474
H  0.00000000 -0.75753211  0.51843474
""".strip()

# QUESTDB Water vertical excitation energies (TBE/AVTZ, eV)
QUESTDB_H2O_REFS = [
    {"idx": 0, "label": "1 ^1A1 (GS)",    "tbe_ev": 0.000},
    {"idx": 1, "label": "1 ^3B1 (n->3s)", "tbe_ev": 7.248},
    {"idx": 2, "label": "1 ^1B1 (n->3s)", "tbe_ev": 7.626},
    {"idx": 3, "label": "1 ^3A2 (n->3p)", "tbe_ev": 9.238},
    {"idx": 4, "label": "1 ^1A2 (n->3p)", "tbe_ev": 9.497},
    {"idx": 5, "label": "1 ^3A1 (n->3s)", "tbe_ev": 9.538},
    {"idx": 6, "label": "2 ^1A1 (n->3s)", "tbe_ev": 9.987},
    {"idx": 7, "label": "2 ^3A1 (buf)",   "tbe_ev": None},
]


def query_gpu_vram(device_id: int = 0) -> str:
    try:
        pid = str(os.getpid())
        proc_vram = ""
        try:
            apps = subprocess.check_output(
                ["nvidia-smi", "--query-compute-apps=pid,used_memory", "--format=csv,noheader"],
                stderr=subprocess.DEVNULL,
            ).decode().splitlines()
            for line in apps:
                parts = [x.strip() for x in line.split(",")]
                if len(parts) >= 2 and parts[0] == pid:
                    proc_vram = f"proc={parts[1]} | "
                    break
        except Exception:
            pass
        out = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=utilization.gpu,memory.used,memory.total", "--format=csv,noheader"],
            stderr=subprocess.DEVNULL,
        ).decode().strip().splitlines()
        vis = os.environ.get("CUDA_VISIBLE_DEVICES", "").strip()
        phys_idx = device_id
        if vis:
            ids = [x.strip() for x in vis.split(",") if x.strip()]
            if 0 <= device_id < len(ids) and ids[device_id].isdigit():
                phys_idx = int(ids[device_id])
        gpu_s = out[phys_idx] if 0 <= phys_idx < len(out) else (out[0] if out else "n/a")
        return f"{proc_vram}{gpu_s}"
    except Exception:
        return "n/a"


def build_h2o_sa8_casscf_reference(
    basis_name: str = "aug-cc-pVDZ",
    nelecas: int = 8,
    ncas: int = 10,
    nroots: int = 8,
    max_dets_per_state: int = 16,
    ci_tol: float = 1e-3,
):
    """Run PySCF SA8-CASSCF(8e,10o)/aug-cc-pVDZ and build multi-state fc.ScfWavefunction."""
    t0 = time.perf_counter()
    mol_sym = gto.M(atom=H2O_QUESTDB_XYZ, basis=basis_name, spin=0, unit="Angstrom", symmetry=True, verbose=0)
    mol = gto.M(atom=H2O_QUESTDB_XYZ, basis=basis_name, spin=0, unit="Angstrom", symmetry=False, verbose=0)

    mf = scf.RHF(mol)
    mf.conv_tol = 1e-12
    mf.kernel()

    mc = mcscf.CASSCF(mol, ncas, nelecas).state_average_([1.0 / nroots] * nroots)
    mc.fcisolver.spin = 0  # Sz=0, NO fix_spin_ so both singlets & triplets appear in natural order
    mc.max_cycle_macro = 100
    mc.run(mf.mo_coeff)

    orbsym = symm.label_orb_symm(mol_sym, mol_sym.irrep_id, mol_sym.symm_orb, mc.mo_coeff, tol=1e-1)
    orbsym_cas = orbsym[mc.ncore : mc.ncore + ncas]
    na_cas = nelecas // 2
    sa_strs = fci.cistring.make_strings(range(ncas), na_cas)

    # Convert PySCF AO basis -> C++ fc.AOBasis and verify machine-precision AO parity
    basis = fc.AOBasis(bool(mol.cart))
    for ib in range(mol.nbas):
        atom_idx = int(mol.bas_atom(ib))
        center = np.asarray(mol.atom_coord(atom_idx), dtype=np.float64)
        l = int(mol.bas_angular(ib))
        exps = np.asarray(mol.bas_exp(ib), dtype=np.float64)
        coeffs = np.ascontiguousarray(mol.bas_ctr_coeff(ib), dtype=np.float64)
        basis.add_shell(center, l, exps, coeffs, bool(mol.cart), "raw", atom_idx)

    rng = np.random.default_rng(0)
    pts = rng.normal(size=(16, 3))
    ao_pyscf = mol.eval_gto("GTOval_cart" if mol.cart else "GTOval_sph", pts)
    ao_cpp = basis.eval_ao(pts)
    ao_max_err = float(np.max(np.abs(ao_pyscf - ao_cpp)))
    if ao_max_err > 1e-11:
        raise RuntimeError(f"PySCF vs C++ AOBasis eval parity failed: max_err={ao_max_err:.3e}")

    # Build union of top-M determinants across all S states
    core_orbs = list(range(int(mc.ncore)))
    det_map: dict[tuple[tuple[int, ...], tuple[int, ...]], int] = {}
    det_a: list[tuple[int, ...]] = []
    det_b: list[tuple[int, ...]] = []
    state_entries: list[list[tuple[int, float]]] = []
    meta_states: list[dict[str, Any]] = []
    e0 = float(mc.e_states[0])

    for s in range(nroots):
        ci = np.asarray(mc.ci[s], dtype=np.float64)
        ss, mult = fci.spin_op.spin_square0(ci, ncas, (na_cas, na_cas))
        ia0, ib0 = np.unravel_index(np.argmax(np.abs(ci)), ci.shape)
        sa0, sb0 = int(sa_strs[ia0]), int(sa_strs[ib0])
        irr = 0
        for p in range(ncas):
            if (sa0 >> p) & 1:
                irr ^= int(orbsym_cas[p])
            if (sb0 >> p) & 1:
                irr ^= int(orbsym_cas[p])
        irr_name = symm.irrep_id2name(mol_sym.groupname, irr)

        entries: list[tuple[int, float]] = []
        retained_w2 = 0.0
        for fi in np.argsort(np.abs(ci).ravel())[::-1]:
            c = float(ci.ravel()[fi])
            if abs(c) < ci_tol:
                break
            ia, ib = divmod(int(fi), ci.shape[1])
            sa, sb = int(sa_strs[ia]), int(sa_strs[ib])
            oa = tuple(core_orbs + [int(mc.ncore) + p for p in range(ncas) if (sa >> p) & 1])
            ob = tuple(core_orbs + [int(mc.ncore) + p for p in range(ncas) if (sb >> p) & 1])
            key = (oa, ob)
            if key not in det_map:
                det_map[key] = len(det_a)
                det_a.append(oa)
                det_b.append(ob)
            entries.append((det_map[key], c))
            retained_w2 += c * c
            if len(entries) >= max_dets_per_state:
                break
        state_entries.append(entries)
        meta_states.append({
            "root": s,
            "energy_ha": float(mc.e_states[s]),
            "de_ev": round(float((mc.e_states[s] - e0) * HA2EV), 4),
            "mult": round(float(mult), 3),
            "s2": round(float(ss), 5),
            "irrep": irr_name,
            "n_det_kept": len(entries),
            "retained_norm2": round(retained_w2, 5),
        })

    K = len(det_a)
    occ_a = np.asarray(det_a, dtype=np.int32)
    occ_b = np.asarray(det_b, dtype=np.int32)
    ci_w = np.zeros((nroots, K), dtype=np.float64)
    for s, entries in enumerate(state_entries):
        for idx, c in entries:
            ci_w[s, idx] = c
        nrm = float(np.linalg.norm(ci_w[s]))
        if nrm > 0.0:
            ci_w[s] /= nrm

    sys_atoms = [
        fc.Atom(mol.atom_symbol(i), int(mol.atom_charge(i)), mol.atom_coord(i).tolist())
        for i in range(mol.natm)
    ]
    sys_spec = fc.SystemSpec(sys_atoms, [int(mol.nelec[0]), int(mol.nelec[1])])
    mo_coeff = np.ascontiguousarray(mc.mo_coeff, dtype=np.float64)
    scf_wf = fc.ScfWavefunction(sys_spec, basis, mo_coeff, None, occ_a, occ_b, ci_w)

    elapsed = time.perf_counter() - t0
    print(
        f"[SA8-CASSCF] H2O ({basis_name}, CAS({nelecas}e,{ncas}o), {nroots} roots, nao={mol.nao}) "
        f"conv={mc.converged} in {elapsed:.2f}s | RHF={mf.e_tot:.6f} Ha | AO parity={ao_max_err:.2e} | union K={K}",
        flush=True,
    )
    for m in meta_states:
        qref = QUESTDB_H2O_REFS[m["root"]]
        tbe_s = f"{qref['tbe_ev']:.3f}" if qref["tbe_ev"] is not None else "  -  "
        print(
            f"  root {m['root']}: E={m['energy_ha']:.6f} Ha (dE={m['de_ev']:6.3f} eV | TBE={tbe_s} eV) | "
            f"2S+1={m['mult']:.2f} {m['irrep']:3s} | kept {m['n_det_kept']:2d} dets (w2={m['retained_norm2']:.4f})",
            flush=True,
        )

    ref_meta = {
        "basis": basis_name,
        "nelecas": nelecas,
        "ncas": ncas,
        "nroots": nroots,
        "nao": int(mol.nao),
        "rhf_energy_ha": float(mf.e_tot),
        "casscf_converged": bool(mc.converged),
        "casscf_trace_ha": float(np.sum(mc.e_states)),
        "ao_max_err": ao_max_err,
        "union_num_dets": K,
        "states": meta_states,
    }
    return mol, scf_wf, ref_meta


def build_nfv2_res_nes_config(mol: gto.Mole, args: argparse.Namespace, ckpt_dir: Path) -> fc.FermiNetConfig:
    cfg = fc.FermiNetConfig()
    cfg.apply_res(H=args.res_h, r=args.res_r, K=args.res_k, ck_ekfac=True)
    d = json.loads(cfg.to_json())

    d["system"]["electrons"] = [int(mol.nelec[0]), int(mol.nelec[1])]
    d["system"]["states"] = int(args.states)
    d["system"]["molecule"] = [
        {
            "symbol": mol.atom_symbol(i),
            "atomic_number": int(mol.atom_charge(i)),
            "coords": mol.atom_coord(i).tolist(),
        }
        for i in range(mol.natm)
    ]

    d["batch_size"] = int(args.batch_size)
    d["network"]["network_type"] = "nodusformer"
    d["network"]["determinants"] = int(args.determinants)
    d["network"]["full_det"] = True
    d["network"]["bias_orbitals"] = True
    d["network"]["rescale_inputs"] = True
    d["network"]["envelope"] = "isotropic"
    d["network"]["jastrow"] = "simple_ee"

    # NodusFormer v2 S1_dv64
    nf = d["network"]["nodusformer"]
    nf["num_layers"] = 4
    nf["embed_dim"] = 48
    nf["num_heads"] = 4
    nf["heads_dim"] = 16
    nf["qk_dim"] = 16
    nf["dense_steps"] = [1, 2, 3]
    nf["lowrank_rank"] = 32
    nf["attn_mode"] = "dense_v"
    nf["use_attn_out_proj"] = True
    nf["pair_rbf_profile"] = "core_resolved"
    nf["use_l0_residual"] = True
    nf["use_neural_pair_jastrow"] = True
    nf["pair_jastrow_hidden_dim"] = 48
    nf["pair_jastrow_scale"] = 0.5
    nf["use_mb_jastrow"] = True
    nf["mb_jastrow_hidden_dim"] = 48
    nf["envelope_sigma_min"] = 0.05

    d["pretrain"]["method"] = "hf"
    d["pretrain"]["iterations"] = int(args.pretrain_iters)
    d["pretrain"]["lr"] = float(args.pretrain_lr)
    d["pretrain"]["scf_fraction"] = float(args.pretrain_scf_fraction)

    d["optim"]["objective"] = "vmc"
    d["optim"]["iterations"] = int(args.train_steps)
    d["optim"]["lr"]["rate"] = float(args.lr)
    d["optim"]["lr"]["delay"] = float(args.lr_delay)
    d["optim"]["lr"]["decay"] = 1.0
    d["optim"]["clip_local_energy"] = float(args.clip_local_energy)
    d["optim"]["clip_median"] = True
    d["optim"]["reset_if_nan"] = True
    d["optim"]["ema_decay"] = float(args.ema_decay)
    d["optim"]["ema_start_step"] = int(args.ema_start_step)
    d["optim"]["res"]["norm_constraint_anneal_steps"] = int(args.train_steps)
    if "ekspring" in d["optim"] and "norm_constraint_anneal_steps" in d["optim"]["ekspring"]:
        d["optim"]["ekspring"]["norm_constraint_anneal_steps"] = int(args.train_steps)

    d["mcmc"]["kernel"] = "rwmh"
    d["mcmc"]["adapt_mode"] = "dual_averaging"
    d["mcmc"]["target_acceptance"] = 0.5
    d["mcmc"]["burn_in"] = int(args.burn_in)
    d["mcmc"]["steps"] = int(args.mcmc_steps)
    d["mcmc"]["move_width"] = float(args.move_width)

    d["log"]["save_path"] = str(ckpt_dir)
    d["log"]["save_frequency"] = 1e9  # managed explicitly

    cfg = fc.FermiNetConfig.from_json(json.dumps(d))
    cfg.validate()
    return cfg


def format_energy_matrix_report(tag: str, step: int, rep: dict[str, Any]) -> dict[str, Any]:
    eigs = np.asarray(rep["eigenvalues_re"], dtype=np.float64)
    eigs_im = np.asarray(rep["eigenvalues_im"], dtype=np.float64)
    eigs_se = np.asarray(rep["eigenvalues_se"], dtype=np.float64)
    exc_ha = np.asarray(rep["excitation_energies"], dtype=np.float64)
    exc_se_ha = np.asarray(rep["excitation_energies_se"], dtype=np.float64)
    exc_ev = exc_ha * HA2EV
    exc_se_ev = exc_se_ha * HA2EV

    print(
        f"\n--- [E_MAT {tag} | step={step}] sweeps={rep['num_sweeps']} samples={rep['num_valid_samples']}/{rep['num_samples']} "
        f"| Tr(E)={rep['trace_energy']:.5f}±{rep['trace_se']:.5f} Ha | max|Im|={rep['max_imag_eigval']:.2e} "
        f"| asym={rep['asymmetry_norm']:.3e} | ema={rep['used_ema_params']} fp64={rep['promoted_fp64']} ---",
        flush=True,
    )
    for s in range(len(eigs)):
        qref = QUESTDB_H2O_REFS[s] if s < len(QUESTDB_H2O_REFS) else {"label": f"State {s}", "tbe_ev": None}
        tbe = qref["tbe_ev"]
        err_s = f"{(exc_ev[s] - tbe):+.3f} eV" if (tbe is not None and s > 0) else "   -    "
        tbe_s = f"{tbe:6.3f}" if tbe is not None else "   -  "
        print(
            f"  S{s} ({qref['label']:15s}): E={eigs[s]:11.6f} ± {eigs_se[s]:.5f} Ha | "
            f"dE={exc_ev[s]:6.3f} ± {exc_se_ev[s]:.3f} eV | TBE={tbe_s} eV | err={err_s}",
            flush=True,
        )

    return {
        "tag": tag,
        "step": int(step),
        "num_states": int(rep["num_states"]),
        "num_sweeps": int(rep["num_sweeps"]),
        "num_samples": int(rep["num_samples"]),
        "num_valid_samples": int(rep["num_valid_samples"]),
        "trace_energy_ha": float(rep["trace_energy"]),
        "trace_variance": float(rep["trace_variance"]),
        "trace_se_ha": float(rep["trace_se"]),
        "max_imag_eigval": float(rep["max_imag_eigval"]),
        "asymmetry_norm": float(rep["asymmetry_norm"]),
        "mean_pmove": float(rep["mean_pmove"]),
        "used_ema_params": bool(rep["used_ema_params"]),
        "promoted_fp64": bool(rep["promoted_fp64"]),
        "eig_info": int(rep["eig_info"]),
        "eigenvalues_re_ha": eigs.tolist(),
        "eigenvalues_im_ha": eigs_im.tolist(),
        "eigenvalues_se_ha": eigs_se.tolist(),
        "excitation_energies_ev": exc_ev.tolist(),
        "excitation_energies_se_ev": exc_se_ev.tolist(),
        "energy_matrix_ha": np.asarray(rep["energy_matrix"], dtype=np.float64).tolist(),
        "energy_matrix_se_ha": np.asarray(rep["energy_matrix_se"], dtype=np.float64).tolist(),
    }


def find_latest_ckpt(ckpt_dir: Path) -> Path | None:
    if not ckpt_dir.is_dir():
        return None
    ckpts = sorted(ckpt_dir.glob("qmcjax_ckpt_*.npz"))
    return ckpts[-1] if ckpts else None


def main():
    p = argparse.ArgumentParser(description="H2O 8-state NES-VMC: NodusFormer v2 (S1_dv64) + RES(H=1)")
    p.add_argument("--out-dir", type=Path, default=Path("/root/autodl-tmp/h2o_nes8_nfv2_res_h1"))
    p.add_argument("--device-id", type=int, default=0)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--precision", default="fp32", choices=["fp32", "fp64"])
    p.add_argument("--states", type=int, default=8)
    p.add_argument("--determinants", type=int, default=16)
    p.add_argument("--batch-size", type=int, default=4096)
    p.add_argument("--pretrain-iters", type=int, default=10000)
    p.add_argument("--pretrain-lr", type=float, default=3e-4)
    p.add_argument("--pretrain-scf-fraction", type=float, default=0.5)
    p.add_argument("--train-steps", type=int, default=100000)
    p.add_argument("--res-h", type=int, default=1)
    p.add_argument("--res-r", type=int, default=128)
    p.add_argument("--res-k", type=int, default=2)
    p.add_argument("--lr", type=float, default=0.05)
    p.add_argument("--lr-delay", type=float, default=10000.0)
    p.add_argument("--ema-decay", type=float, default=0.999)
    p.add_argument("--ema-start-step", type=int, default=0)
    p.add_argument("--clip-local-energy", type=float, default=5.0)
    p.add_argument("--burn-in", type=int, default=150)
    p.add_argument("--mcmc-steps", type=int, default=5)
    p.add_argument("--move-width", type=float, default=0.06)
    p.add_argument("--log-every", type=int, default=100)
    p.add_argument("--eval-every", type=int, default=2000)
    p.add_argument("--eval-sweeps", type=int, default=4)
    p.add_argument("--final-eval-sweeps", type=int, default=32)
    p.add_argument("--force", action="store_true")
    args = p.parse_args()

    out_dir: Path = args.out_dir
    ckpt_dir = out_dir / "ckpts"
    out_dir.mkdir(parents=True, exist_ok=True)
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    print(
        f"========================================================================\n"
        f"H2O {args.states}-State NES-VMC | NodusFormer v2 (S1_dv64) + RES(H={args.res_h}, r={args.res_r}, K={args.res_k})\n"
        f"B={args.batch_size} | precision={args.precision.upper()} | pretrain={args.pretrain_iters} + train={args.train_steps}\n"
        f"out_dir={out_dir}\n"
        f"========================================================================",
        flush=True,
    )

    mol, scf_wf, ref_meta = build_h2o_sa8_casscf_reference(
        basis_name="aug-cc-pVDZ",
        nelecas=8,
        ncas=10,
        nroots=args.states,
        max_dets_per_state=args.determinants,
    )
    (out_dir / "sa8_casscf_ref.json").write_text(json.dumps(ref_meta, indent=2) + "\n")

    cfg = build_nfv2_res_nes_config(mol, args, ckpt_dir)
    (out_dir / "config.json").write_text(cfg.to_json() + "\n")

    tr = fc.GpuTrainer(
        cfg,
        precision=args.precision,
        device_id=args.device_id,
        seed=args.seed,
        verbose=True,
        write_outputs=False,
        print_every=max(args.log_every, 1000000),  # script prints structured summary
    )
    tr.set_scf(scf_wf)
    tr.initialize()
    print(
        f"[Init] device={tr.device_name} | params={tr.num_params:,} | GPU: {query_gpu_vram(args.device_id)}",
        flush=True,
    )

    post_pretrain_marker = out_dir / "post_pretrain.done"
    latest_ckpt = None if args.force else find_latest_ckpt(ckpt_dir)
    if latest_ckpt is not None:
        tr.restore_checkpoint(str(latest_ckpt))
        print(f"[Resume] Restored checkpoint {latest_ckpt.name} at step={tr.step_index}", flush=True)

    emat_jsonl = out_dir / "energy_matrix_history.jsonl"
    hist_csv = out_dir / "train_history.csv"
    write_csv_header = not hist_csv.exists() or args.force

    # Phase 1: Multi-state SA8-CASSCF orbital pretraining (skipped if already restored after pretrain)
    if int(tr.step_index) == 0 and (args.force or not post_pretrain_marker.exists()):
        if args.pretrain_iters > 0:
            t_p0 = time.perf_counter()
            losses = tr.pretrain(args.pretrain_iters)
            pre_s = time.perf_counter() - t_p0
            print(
                f"[Pretrain DONE] {args.pretrain_iters} iters in {pre_s:.1f}s "
                f"({pre_s / args.pretrain_iters * 1000.0:.1f} ms/iter) | "
                f"MSE {losses[0]:.4e} -> {losses[-1]:.4e} | GPU: {query_gpu_vram(args.device_id)}",
                flush=True,
            )
            (out_dir / "pretrain_summary.json").write_text(
                json.dumps(
                    {
                        "iterations": args.pretrain_iters,
                        "wall_seconds": round(pre_s, 2),
                        "ms_per_iter": round(pre_s / args.pretrain_iters * 1000.0, 2),
                        "loss_first": float(losses[0]),
                        "loss_last": float(losses[-1]),
                        "loss_checkpoints": [
                            {"iter": i, "mse": float(losses[i])}
                            for i in sorted(set(list(range(0, len(losses), max(1, len(losses) // 100))) + [len(losses) - 1]))
                        ],
                    },
                    indent=2,
                )
                + "\n"
            )
        tr.burn_in(args.burn_in)
        saved = tr.save_checkpoint(str(ckpt_dir))
        post_pretrain_marker.write_text(f"ckpt={saved}\n")
        print(f"[Burn-in DONE] Saved post-pretrain checkpoint -> {saved}", flush=True)

        # Post-pretrain 8x8 energy-matrix sanity check
        rep0 = tr.evaluate_energy_matrix(num_sweeps=2, mcmc_steps_per_sweep=args.mcmc_steps, use_ema=False, promote_fp64=False)
        rec0 = format_energy_matrix_report("POST-PRETRAIN", 0, rep0)
        with open(emat_jsonl, "a") as f:
            f.write(json.dumps(rec0) + "\n")

    # Phase 2: 100k-step VMC training with RES(H=1)
    csv_mode = "w" if write_csv_header else "a"
    csv_f = open(hist_csv, csv_mode, newline="")
    csv_w = csv.writer(csv_f)
    if write_csv_header:
        csv_w.writerow([
            "step", "trace_energy_ha", "roll100_trace_ha", "variance", "pmove",
            "mcmc_width", "step_ms", "mcmc_ms", "el_ms", "opt_ms", "lr", "step_norm", "rollbacks",
        ])
        csv_f.flush()

    e_buf: list[float] = []
    v_buf: list[float] = []
    ms_buf: list[float] = []
    rollbacks = 0
    t_train0 = time.perf_counter()

    try:
        cur = int(tr.step_index)
        while cur < args.train_steps:
            st = tr.step()
            cur = int(tr.step_index)
            e_val = float(st["energy"])
            v_val = float(st["variance"])
            ms_val = float(st["step_time_ms"])
            if not np.isfinite(e_val) or not np.isfinite(v_val):
                rollbacks += 1
            e_buf.append(e_val)
            v_buf.append(v_val)
            ms_buf.append(ms_val)

            if cur % args.log_every == 0 or cur == args.train_steps:
                w0 = max(0, len(e_buf) - 100)
                e_roll = float(np.mean(e_buf[w0:]))
                v_roll = float(np.mean(v_buf[w0:]))
                ms_med = float(np.median(ms_buf[max(0, len(ms_buf) - 50) :]))
                eta_h = (args.train_steps - cur) * ms_med / 3600000.0
                print(
                    f"[step {cur:6d}/{args.train_steps}] Tr(E)={e_val:10.4f} (r100={e_roll:10.4f}) | "
                    f"var={v_roll:.3e} | pmove={st['pmove']:.3f} w={st['mcmc_width']:.4f} | "
                    f"{ms_med:.1f}ms (mcmc={st['mcmc_time_ms']:.1f}, E_L={st['energy_time_ms']:.1f}, opt={st['update_time_ms']:.1f}) | "
                    f"lr={st['learning_rate']:.4g} | ETA={eta_h:.1f}h | rb={rollbacks}",
                    flush=True,
                )
                csv_w.writerow([
                    cur, f"{e_val:.8f}", f"{e_roll:.8f}", f"{v_val:.6e}",
                    f"{st['pmove']:.4f}", f"{st['mcmc_width']:.5f}",
                    f"{ms_val:.2f}", f"{st['mcmc_time_ms']:.2f}", f"{st['energy_time_ms']:.2f}",
                    f"{st['update_time_ms']:.2f}", f"{st['learning_rate']:.6g}", f"{st['step_norm']:.6g}", rollbacks,
                ])
                csv_f.flush()

            if args.eval_every > 0 and cur % args.eval_every == 0 and cur < args.train_steps:
                saved = tr.save_checkpoint(str(ckpt_dir))
                print(f"[Ckpt] Saved step {cur} -> {saved} | GPU: {query_gpu_vram(args.device_id)}", flush=True)
                rep = tr.evaluate_energy_matrix(
                    num_sweeps=args.eval_sweeps,
                    mcmc_steps_per_sweep=args.mcmc_steps,
                    use_ema=(args.ema_decay > 0.0),
                    promote_fp64=False,
                )
                rec = format_energy_matrix_report(f"STEP-{cur}", cur, rep)
                with open(emat_jsonl, "a") as f:
                    f.write(json.dumps(rec) + "\n")
    finally:
        csv_f.close()

    train_wall_s = time.perf_counter() - t_train0
    final_step = int(tr.step_index)
    num_params = int(tr.num_params)
    final_ckpt = tr.save_checkpoint(str(ckpt_dir))
    live_params = np.asarray(tr.params, dtype=np.float64).copy()
    ema_params = np.asarray(tr.ema_params, dtype=np.float64).copy()
    has_ema = (ema_params.size == live_params.size) and bool(np.all(np.isfinite(ema_params)))
    walkers = np.asarray(tr.walkers, dtype=np.float64).copy()
    np.savez(
        out_dir / "final_weights.npz",
        params_live=live_params,
        params_ema=ema_params if has_ema else live_params,
        walkers=walkers,
        step=final_step,
    )
    print(f"\n[Train DONE] {final_step} steps in {train_wall_s/3600.0:.2f}h | ckpt={final_ckpt}", flush=True)

    # Free the FP32 training trainer BEFORE creating the native FP64 evaluator so 32 GB GPUs
    # (e.g. RTX 5090) have full VRAM headroom for high-precision FP64 8x8 energy-matrix evaluation!
    del tr
    gc.collect()

    eval_d = json.loads(cfg.to_json())
    eval_d["optim"]["optimizer"] = "none"
    eval_d["optim"]["ema_decay"] = 0.0
    eval_cfg = fc.FermiNetConfig.from_json(json.dumps(eval_d))
    eval_cfg.validate()
    eval_tr = fc.GpuTrainer(
        eval_cfg,
        precision="fp64",
        device_id=args.device_id,
        seed=args.seed + 1000,
        verbose=False,
        write_outputs=False,
    )
    eval_tr.initialize()

    # Phase 3: Final high-precision native FP64 8x8 energy-matrix diagonalization
    eval_tr.params = ema_params if has_ema else live_params
    eval_tr.walkers = walkers
    rep_ema_f64 = eval_tr.evaluate_energy_matrix(
        num_sweeps=args.final_eval_sweeps,
        mcmc_steps_per_sweep=max(args.mcmc_steps, 10),
        use_ema=False,
        promote_fp64=False,
    )
    rep_ema_f64["used_ema_params"] = bool(has_ema)
    rep_ema_f64["promoted_fp64"] = True
    rec_ema = format_energy_matrix_report("FINAL-EMA-FP64", final_step, rep_ema_f64)

    eval_tr.params = live_params
    eval_tr.walkers = walkers
    rep_live_f64 = eval_tr.evaluate_energy_matrix(
        num_sweeps=args.final_eval_sweeps,
        mcmc_steps_per_sweep=max(args.mcmc_steps, 10),
        use_ema=False,
        promote_fp64=False,
    )
    rep_live_f64["used_ema_params"] = False
    rep_live_f64["promoted_fp64"] = True
    rec_live = format_energy_matrix_report("FINAL-LIVE-FP64", final_step, rep_live_f64)

    summary = {
        "system": "H2O (QUESTDB water.xyz)",
        "states": args.states,
        "batch_size": args.batch_size,
        "precision": args.precision,
        "pretrain_iters": args.pretrain_iters,
        "train_steps": final_step,
        "train_wall_seconds": round(train_wall_s, 2),
        "num_params": num_params,
        "rollbacks": rollbacks,
        "sa8_casscf_ref": ref_meta,
        "questdb_refs": QUESTDB_H2O_REFS,
        "final_ema_fp64": rec_ema,
        "final_live_fp64": rec_live,
    }
    (out_dir / "final_summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(f"[ALL DONE] Summary written to {out_dir / 'final_summary.json'}", flush=True)


if __name__ == "__main__":
    main()
