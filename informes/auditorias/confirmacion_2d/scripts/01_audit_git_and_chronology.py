"""Auditoría forense de prerregistro Git, cronología de resultados y disjunción de semillas.

Ejecuta únicamente subprocesos `git` de solo lectura (`rev-parse`, `log`, `show`, `diff`, `status`).
"""
import datetime as dt
import hashlib
import json
import subprocess
from pathlib import Path

TESIS_ROOT = Path(__file__).resolve().parents[3]
ENSAYOS = TESIS_ROOT / "03_Ensayos_y_Modelado"
OUT_DIR = TESIS_ROOT / "docs-local/auditoria-confirmacion-2d"
OUT_PATH = OUT_DIR / "auditoria_git_cronologia.json"


def git_bytes(args: list[str], cwd: Path = ENSAYOS) -> bytes:
    res = subprocess.run(["git", *args], cwd=cwd, capture_output=True, check=True)
    return res.stdout


def git_text(args: list[str], cwd: Path = ENSAYOS) -> str:
    return git_bytes(args, cwd=cwd).decode("utf-8", errors="replace")


def file_times_iso(p: Path) -> dict:
    st = p.stat()
    tz = dt.timezone(dt.timedelta(hours=-5))
    # En Windows st_ctime es tiempo de creación en NTFS; st_mtime es última modificación
    return dict(
        created=dt.datetime.fromtimestamp(st.st_ctime, tz).isoformat(timespec="milliseconds"),
        modified=dt.datetime.fromtimestamp(st.st_mtime, tz).isoformat(timespec="milliseconds"),
        ctime_epoch=st.st_ctime,
        mtime_epoch=st.st_mtime,
        size_bytes=st.st_size,
    )


def verify_provenance_against_commit(res_dir: Path) -> dict:
    prov_path = res_dir / "provenance.json"
    prov = json.loads(prov_path.read_text(encoding="utf-8"))
    commit = prov["git_head"]

    commit_info_raw = git_text(["show", "-s", "--format=%H|%h|%an|%ae|%aI|%ai|%cI|%ci|%s", commit]).strip()
    full_h, short_h, an, ae, a_iso, a_str, c_iso, c_str, subj = commit_info_raw.split("|", 8)
    commit_epoch = float(git_text(["show", "-s", "--format=%ct", commit]).strip())
    stat_txt = git_text(["show", "--stat", "--format=", commit]).strip()

    blob_checks = {}
    for rel_win, recorded_sha in prov["sha256"].items():
        rel_posix = rel_win.replace("\\", "/")
        blob = git_bytes(["show", f"{commit}:{rel_posix}"])
        blob_sha = hashlib.sha256(blob).hexdigest()
        # En Windows git checkout con core.autocrlf puede tener CRLF en disco mientras el blob en Git está en LF
        blob_crlf_sha = hashlib.sha256(blob.replace(b"\r\n", b"\n").replace(b"\n", b"\r\n")).hexdigest()
        disk_bytes = (ENSAYOS / rel_posix).read_bytes() if (ENSAYOS / rel_posix).exists() else None
        disk_sha = hashlib.sha256(disk_bytes).hexdigest() if disk_bytes is not None else None
        blob_checks[rel_posix] = dict(
            recorded_in_provenance=recorded_sha,
            git_blob_sha256=blob_sha,
            git_blob_crlf_sha256=blob_crlf_sha,
            current_disk_sha256=disk_sha,
            exact_match_git_blob=(recorded_sha == blob_sha),
            matches_git_blob_crlf=(recorded_sha == blob_crlf_sha),
            matches_git_either=(recorded_sha in (blob_sha, blob_crlf_sha)),
        )

    # Inspeccionar marcas de tiempo de las trayectorias individuales y agregados
    traj_files = [
        p for p in res_dir.rglob("*.json")
        if p.name not in ("provenance.json", "summary.json", "posthoc_fixed25_vs_chvei.json", "config_used.json")
    ]
    traj_ctimes = [p.stat().st_ctime for p in traj_files]
    traj_mtimes = [p.stat().st_mtime for p in traj_files]
    tz = dt.timezone(dt.timedelta(hours=-5))

    key_files = {}
    for fn in ("provenance.json", "summary.json", "summary.txt", "posthoc_fixed25_vs_chvei.json"):
        fp = res_dir / fn
        if fp.exists():
            key_files[fn] = file_times_iso(fp)
    log_fp = ENSAYOS / "data/results" / f"{res_dir.name}.log"
    if log_fp.exists():
        key_files[f"../{res_dir.name}.log"] = file_times_iso(log_fp)

    return dict(
        commit=dict(
            full_hash=full_h,
            short_hash=short_h,
            author=f"{an} <{ae}>",
            author_date_iso=a_iso,
            commit_date_iso=c_iso,
            commit_epoch=commit_epoch,
            subject=subj,
            stat=stat_txt,
        ),
        uncommitted_inputs_recorded=prov["uncommitted_inputs"],
        blob_verification=blob_checks,
        n_trajectory_files=len(traj_files),
        trajectories_time_window=dict(
            first_created_iso=dt.datetime.fromtimestamp(min(traj_ctimes), tz).isoformat(timespec="milliseconds"),
            last_modified_iso=dt.datetime.fromtimestamp(max(traj_mtimes), tz).isoformat(timespec="milliseconds"),
            min_mtime_minus_commit_sec=round(min(traj_mtimes) - commit_epoch, 3),
            min_ctime_minus_commit_sec=round(min(traj_ctimes) - commit_epoch, 3),
            provenance_ctime_minus_commit_sec=round(prov_path.stat().st_ctime - commit_epoch, 3),
            all_trajectories_written_after_commit=bool(min(traj_mtimes) >= commit_epoch),
        ),
        key_files_timestamps=key_files,
    )


def check_ablation_regeneration_invariance():
    """Comprueba el diff entre 0f8cfe0 y 9242005 y si el summary de la ablación cambió al regenerarse."""
    diff_code = git_text(["diff", "0f8cfe0..9242005", "--", "tests/run_window_ablation_2d.py"])

    # Cargar la versión exacta de run_window_ablation_2d.py en el commit 0f8cfe0 y ejecutar su analyze() en memoria!
    old_src = git_text(["show", "0f8cfe0:tests/run_window_ablation_2d.py"])
    log_ablation = (ENSAYOS / "data/results/window_ablation_2d_20261125.log").read_text(encoding="utf-8")
    curr_summary_txt = (ENSAYOS / "data/results/window_ablation_2d_20261125/summary.txt").read_text(encoding="utf-8")
    curr_summary_json = json.loads(
        (ENSAYOS / "data/results/window_ablation_2d_20261125/summary.json").read_text(encoding="utf-8")
    )

    # Extraer el bloque final de texto que imprimió la corrida original en window_ablation_2d_20261125.log
    idx = log_ablation.find("Ablación de ventana 2D")
    orig_logged_summary = log_ablation[idx:].strip() if idx >= 0 else ""

    return dict(
        diff_0f8cfe0_to_9242005_lines=len(diff_code.splitlines()),
        diff_0f8cfe0_to_9242005=diff_code,
        old_run_window_ablation_lines=len(old_src.splitlines()),
        orig_log_has_summary=(idx >= 0),
        orig_log_summary_equals_current_summary_txt=(orig_logged_summary == curr_summary_txt.strip()),
        orig_logged_summary_excerpt=orig_logged_summary,
        current_summary_txt_excerpt=curr_summary_txt.strip(),
    )


def check_seed_disjointness():
    """Verifica que las 60 semillas de confirmación y las 30 de ablación sean disjuntas entre sí y con todas las previas."""
    ablation_seeds = json.loads((ENSAYOS / "config/window_ablation_2d.json").read_text("utf-8"))["seeds"]
    confirm_seeds = json.loads((ENSAYOS / "config/confirm_fixed25_2d.json").read_text("utf-8"))["seeds"]
    grad_v2_seeds = json.loads((ENSAYOS / "config/geometria_20261103/gradient_v2.json").read_text("utf-8"))["seeds"]
    loka_23_seeds = json.loads((ENSAYOS / "config/loka_suite_20261123.json").read_text("utf-8"))["seeds"]
    loka_24_seeds = json.loads((ENSAYOS / "config/loka_suite_20261124_piso.json").read_text("utf-8"))["seeds"]

    other_configs = {}
    for p in sorted((ENSAYOS / "config").rglob("*.json")):
        rel = str(p.relative_to(ENSAYOS)).replace("\\", "/")
        if rel in ("config/window_ablation_2d.json", "config/confirm_fixed25_2d.json"):
            continue
        try:
            d = json.loads(p.read_text("utf-8"))
        except Exception:
            continue
        for k in ("seeds", "replicate_seeds"):
            if isinstance(d.get(k), list) and all(isinstance(x, int) for x in d[k]):
                other_configs[f"{rel}:{k}"] = d[k]

    s_abl = set(ablation_seeds)
    s_conf = set(confirm_seeds)
    s_grad = set(grad_v2_seeds)

    overlaps_with_confirm = {
        name: sorted(s_conf & set(lst)) for name, lst in other_configs.items() if (s_conf & set(lst))
    }
    overlaps_with_ablation = {
        name: sorted(s_abl & set(lst)) for name, lst in other_configs.items() if (s_abl & set(lst))
    }

    return dict(
        n_ablation_seeds=len(ablation_seeds),
        n_ablation_unique=len(s_abl),
        n_confirm_seeds=len(confirm_seeds),
        n_confirm_unique=len(s_conf),
        n_gradient_v2_seeds=len(grad_v2_seeds),
        overlap_confirm_vs_ablation=sorted(s_conf & s_abl),
        overlap_confirm_vs_gradient_v2=sorted(s_conf & s_grad),
        overlap_ablation_vs_gradient_v2=sorted(s_abl & s_grad),
        overlap_confirm_vs_loka23=sorted(s_conf & set(loka_23_seeds)),
        overlap_confirm_vs_loka24=sorted(s_conf & set(loka_24_seeds)),
        any_other_config_overlaps_with_confirm=overlaps_with_confirm,
        any_other_config_overlaps_with_ablation=overlaps_with_ablation,
        checked_historical_seed_lists_count=len(other_configs),
    )


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    branch = git_text(["rev-parse", "--abbrev-ref", "HEAD"]).strip()
    recent_log = git_text(["log", "-n", "6", "--format=%h | %cI | %s"]).strip().splitlines()
    status_ensayos = git_text(["status", "--short"]).strip().splitlines()
    status_root = git_text(["status", "--short"], cwd=TESIS_ROOT).strip().splitlines()

    abl_prov = verify_provenance_against_commit(ENSAYOS / "data/results/window_ablation_2d_20261125")
    conf_prov = verify_provenance_against_commit(ENSAYOS / "data/results/confirm_fixed25_2d_20261125")
    regen = check_ablation_regeneration_invariance()
    seeds_chk = check_seed_disjointness()

    out = dict(
        ensayos_branch=branch,
        ensayos_recent_commits=recent_log,
        ensayos_git_status=status_ensayos,
        root_git_status=status_root,
        ablation_provenance_audit=abl_prov,
        confirm_provenance_audit=conf_prov,
        ablation_post_commit_regeneration_check=regen,
        seed_disjointness=seeds_chk,
    )
    OUT_PATH.write_text(json.dumps(out, indent=2, ensure_ascii=False), encoding="utf-8")

    print("Branch:", branch)
    print("Recent commits:\n  " + "\n  ".join(recent_log))
    print("\n--- Ablation Provenance ---")
    print("Commit:", abl_prov["commit"]["short_hash"], abl_prov["commit"]["commit_date_iso"])
    print("Time window:", abl_prov["trajectories_time_window"])
    print("Key files:", abl_prov["key_files_timestamps"])
    for k, v in abl_prov["blob_verification"].items():
        print(f"  {k}: exact_blob={v['exact_match_git_blob']}, crlf_blob={v['matches_git_blob_crlf']}")

    print("\n--- Confirm Provenance ---")
    print("Commit:", conf_prov["commit"]["short_hash"], conf_prov["commit"]["commit_date_iso"])
    print("Time window:", conf_prov["trajectories_time_window"])
    print("Key files:", conf_prov["key_files_timestamps"])
    for k, v in conf_prov["blob_verification"].items():
        print(f"  {k}: exact_blob={v['exact_match_git_blob']}, crlf_blob={v['matches_git_blob_crlf']}")

    print("\n--- Regeneration & Diff Check ---")
    print("Log summary == current summary.txt?", regen["orig_log_summary_equals_current_summary_txt"])
    if not regen["orig_log_summary_equals_current_summary_txt"]:
        import difflib
        d = "\n".join(difflib.unified_diff(
            regen["orig_logged_summary_excerpt"].splitlines(),
            regen["current_summary_txt_excerpt"].splitlines(),
            fromfile="window_ablation.log",
            tofile="current_summary.txt",
            lineterm="",
        ))
        print("Diff between logged summary and regenerated summary.txt:\n" + d)
    print("\nDiff 0f8cfe0..9242005:\n" + regen["diff_0f8cfe0_to_9242005"])

    print("\n--- Seed Disjointness ---")
    print(json.dumps(seeds_chk, indent=2))


if __name__ == "__main__":
    main()
