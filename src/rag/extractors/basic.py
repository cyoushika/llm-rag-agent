from __future__ import annotations
import re,hashlib
from datetime import datetime,timezone
from typing import List
from pathlib import Path
from src.rag.rag_types import Document

try:
    from docx import Document as DocxDoc
except Exception:
    DocxDoc = None

try:
    from pypdf import PdfReader
except Exception:
    PdfReader = None

try:
    from pdfminer.high_level import extract_text as pdfminer_extract_text
except Exception:
    pdfminer_extract_text = None

def _sha1_text(s:str)->str:
    return hashlib.sha1(s.encode("utf-8",errors="ignore")).hexdigest()

def load_documents_from_dir(root:str,exts=("txt","md","docx","pdf"))->List[Document]:
    docs:List[Document] = []
    for p in Path(root).rglob("*"):
        if not p.is_file():
            continue
        ext = p.suffix.lower().lstrip(".")
        if(ext not in exts):
            continue
        text,meta = extract_text(str(p),ext)
        stat = p.stat()
        doc = Document(
            doc_id=_sha1_text(str(p.resolve())),
            path=str(p),
            text=text,
            ext=ext,
            mime_type=_guess_mime(ext),
            modified_at=datetime.fromtimestamp(stat.st_mtime,tz=timezone.utc).isoformat()+"Z",
            size_bytes=stat.st_size,
            checksum_sha1=_sha1_text(text[:1_000_000]),
            meta=meta
        )
        docs.append(doc)
    return docs

def extract_text(path:str,ext:str):
    ext = ext.lower()
    if(ext in ("txt","md")):
        text = Path(path).read_text("utf-8",errors="ignore")
        meta = {}
        if(ext == "md"):
            titles = re.findall(r"^(#{1,2})\s*(.+)$",text,flags=re.MULTILINE)
            meta["headings"] = [t[1].strip() for t in titles[:50]]
        return text,meta
    
    if(ext == "docx"):
        if(DocxDoc is None):
            raise RuntimeError("缺少 python-docx 依赖：pip install python-docx")
        d = DocxDoc(path)
        paras = [p.text.strip() for p in d.paragraphs if p.text and p.text.strip()]
        text = "\n".join(paras)
        return text,{}
    
    if ext == "pdf":
        # 先试 pdfminer（更强），失败再回 pypdf（更快）
        if pdfminer_extract_text is not None:
            try:
                text = pdfminer_extract_text(path) or ""
                return text, {}  # page_count 可选再用 pypdf 补
            except Exception:
                pass
        if PdfReader is None:
            raise RuntimeError("缺少 pypdf 依赖：pip install pypdf")
        reader = PdfReader(path)
        pages = []
        for i, page in enumerate(reader.pages):
            try:
                pages.append(page.extract_text() or "")
            except Exception:
                pages.append("")
        text = "\n".join(pages)
        return text, {"page_count": len(pages)}
    
    raise ValueError(f"不支持的扩展名:.{ext}")

def _guess_mime(ext: str) -> str:
    return {
        "txt": "text/plain",
        "md": "text/markdown",
        "docx": "application/vnd.openxmlformats-officedocument.wordprocessingml.document",
        "pdf": "application/pdf",
    }.get(ext, "application/octet-stream")
