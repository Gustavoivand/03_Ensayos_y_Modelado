"""Regenera REPORTE_AUDITORIA.tex desde REPORTE_AUDITORIA.md con el conversor del proyecto.

La primera compilación (scripts/06_md_to_latex.py de esta carpeta) terminó con errores de
LaTeX; sus archivos se conservan como REPORTE_AUDITORIA_original_con_errores.{tex,pdf}.
Uso:  python docs-local/auditoria-confirmacion-2d/scripts/08_regenerar_latex.py
"""
import importlib.util
from pathlib import Path

HERE = Path(__file__).resolve().parents[1]
CONV = HERE.parent / "revision-oraculo-2d" / "scripts" / "06_md_to_latex.py"
spec = importlib.util.spec_from_file_location("md2tex", CONV)
md2tex = importlib.util.module_from_spec(spec)
spec.loader.exec_module(md2tex)

if __name__ == "__main__":
    tex = md2tex.convert((HERE / "REPORTE_AUDITORIA.md").read_text(encoding="utf-8"),
                         author=r"Auditoría independiente de la ablación y de la confirmación 2D")
    out = HERE / "REPORTE_AUDITORIA.tex"
    out.write_text(tex, encoding="utf-8")
    print(out)
