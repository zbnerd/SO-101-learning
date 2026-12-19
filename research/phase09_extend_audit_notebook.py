"""Prepare a read-only integrity audit of a specific Kaggle CPU result. No new trials."""
import json
from pathlib import Path
import sys
from phase09_extend_receipt import OUT, ROOT


def build(target):
    doc = json.loads((OUT/"data_receipt.json").read_text())
    assert doc["version"]=="geekdele/so101-phase09-extend-data-00/1"
    slug = "so101-phase09-extend-audit"
    meta = dict(id="geekdele/"+slug, title="SO101 Phase09 Extend Audit", code_file=slug+".ipynb",
                language="python", kernel_type="notebook", is_private=True, enable_gpu=False,
                enable_internet=False,enable_tpu=False,kernel_sources=[doc["version"].rsplit("/",1)[0]],
                dataset_sources=[],competition_sources=[],model_sources=[])
    cells = [dict(cell_type="markdown",metadata={},source="# 9r-f · 저장된 원본 시연 재검사\n"
                  "48개 감사 파일과 시연 14개를 읽어 해시, 명령, 관측 시각과 형태를 대조한다. 새 실행은 없다.")]
    for source in ("%%writefile extend_data_v1.json\n"+json.dumps(doc),
                   (ROOT/"research/phase09_extend_audit.py").read_text()):
        cells.append(dict(cell_type="code",source=source,execution_count=None,metadata={},outputs=[]))
    book = dict(cells=cells,metadata={"kernelspec":{"name":"python3","language":"python",
                 "display_name":"Python 3"}},nbformat=4,nbformat_minor=4)
    target.mkdir(parents=True,exist_ok=True)
    (target/meta["code_file"]).write_text(json.dumps(book,ensure_ascii=False))
    (target/"kernel-metadata.json").write_text(json.dumps(meta,indent=2))


if __name__ == "__main__":
    build(Path(sys.argv[1]))
