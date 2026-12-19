"""Build private CPU notebooks for missing MP4s. Does not submit or download data."""

import json
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent


def build(base):
    source = (HERE/"phase09_real_media.py").read_text()
    manifest = (HERE/"phase09_real_media.json").read_text()
    for index in range(1, 5):
        slug = f"so101-phase09-real-media-{index:02d}"
        folder = base/f"{slug}-v1"
        folder.mkdir(parents=True, exist_ok=True)
        meta = dict(id="geekdele/"+slug, title=f"SO101 Phase09 Real Media {index:02d}",
                    code_file=slug+".ipynb", language="python", kernel_type="notebook",
                    enable_internet=True, is_private=True, enable_gpu=False, enable_tpu=False,
                    dataset_sources=["geekdele/so101-bench-real-sample"], kernel_sources=[])
        desc = (f"# SO-101 누락 영상 확보 {index}/4\n"
                "기존 데이터셋을 읽기 전용으로 연결하고 원본에 있는 누락 MP4만 내려받습니다. "
                "최초 참조 순서와 누적 바이트로 나누며 각 파일의 크기와 SHA-256을 확인합니다. "
                "작업 종료 시 real_media 폴더에 원본 폴더 구조와 확인 목록을 보관합니다.")
        cells = [dict(cell_type="markdown", metadata={}, source=desc)]
        for text in ["%%writefile /kaggle/working/phase09_real_media.json\n"+manifest,
                     "%%writefile /kaggle/working/phase09_real_media.py\n"+source,
                     f"from phase09_real_media import export\nexport({index})"]:
            cells.append(dict(cell_type="code", source=text, metadata={}, outputs=[], execution_count=None))
        nb = dict(cells=cells, metadata=dict(kernelspec=dict(name="python3", display_name="Python 3",
                                                            language="python")), nbformat=4, nbformat_minor=4)
        (folder/meta["code_file"]).write_text(json.dumps(nb, ensure_ascii=False))
        (folder/"kernel-metadata.json").write_text(json.dumps(meta, indent=2)+"\n")


if __name__ == "__main__":
    build(Path(sys.argv[1]))
