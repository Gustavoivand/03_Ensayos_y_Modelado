"""Documento LaTeX compuesto: síntesis + revisión (Parte I) + auditoría (Parte II).

Uso:  python docs-local/revision-oraculo-2d/scripts/07_build_informe_completo.py
Genera docs-local/revision-oraculo-2d/INFORME_REVISIONES_AUDITORIAS_2D.tex. Los Markdown
de origen no se modifican; el conversor es 06_md_to_latex.py (modo no autónomo).
"""
import importlib.util
from pathlib import Path

HERE = Path(__file__).resolve().parents[1]          # docs-local/revision-oraculo-2d
DOCS = HERE.parent                                   # docs-local
spec = importlib.util.spec_from_file_location("md2tex", HERE / "scripts" / "06_md_to_latex.py")
md2tex = importlib.util.module_from_spec(spec)
spec.loader.exec_module(md2tex)

PARTS = [
    ("Síntesis y conclusiones de las auditorías", DOCS / "SINTESIS_AUDITORIAS_2D.md", ""),
    ("Parte I. Revisión de la campaña con oráculo 2D (planar\\_oracle\\_suite\\_20261125)",
     HERE / "REPORTE_REVISION.md", ""),
    ("Parte II. Auditoría de la ablación de ventana y de la confirmación prerregistrada",
     DOCS / "auditoria-confirmacion-2d" / "REPORTE_AUDITORIA.md", "../auditoria-confirmacion-2d/"),
]
OUT = HERE / "INFORME_REVISIONES_AUDITORIAS_2D.tex"


def build():
    body = [md2tex.PREAMBLE,
            r"\title{\bfseries Revisiones y auditorías independientes del banco 2D con oráculo}",
            r"\author{Tesis: optimización biobjetivo barata-costosa con aplicación estructural}",
            r"\date{2026-11-25}", r"\maketitle", r"\tableofcontents", r"\clearpage"]
    for title, path, prefix in PARTS:
        body.append(rf"\part*{{{title}}}\addcontentsline{{toc}}{{part}}{{{title}}}")
        body.append(md2tex.convert(path.read_text(encoding="utf-8"), standalone=False, img_prefix=prefix))
        body.append(r"\clearpage")
    body.append(r"\end{document}")
    OUT.write_text("\n".join(body) + "\n", encoding="utf-8")
    return OUT


if __name__ == "__main__":
    print(build())
