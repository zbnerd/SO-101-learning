"""Run with the Kaggle CLI Python environment. Keep all video and 9u raw blocks remote."""
from collections import Counter
from pathlib import Path
import re
import subprocess
import sys
from kaggle import api
from kaggle.api.kaggle_api_extended import ApiListKernelSessionOutputRequest

ALLOW = r"^(?:(?!progress)[a-z_0-9]+\.csv|runtime\.json|replay\.zip)$"


def retrieve(folder, job, version=1):
    kernel = "geekdele/so101-rpl-"+job+"/"+str(version)
    status = subprocess.check_output(["kaggle","kernels","status",kernel], text=True)
    assert "Status.COMPLETE" in status, status
    subprocess.run(["kaggle","kernels","pull",kernel,"-m","-p",str(folder/(job+"src"))], check=True)
    root = folder/(job+"out")
    root.mkdir(exist_ok=True)
    # 'kernels files' uses leaf names. Verify their multiplicities against the versioned full paths.
    leaves = []
    token = None
    while True:
        reply = api.kernels_list_files(kernel, page_token=token, page_size=200)
        leaves.extend(f.name for f in reply.files)
        token = reply.next_page_token
        if not token:
            break
    names = []
    with api.build_kaggle_client() as client:
        q = ApiListKernelSessionOutputRequest()
        q.user_name, q.kernel_slug, _ = kernel.split("/")
        q.version_label = api._kernel_version_label(str(version))
        while True:
            api._set_paging(q, 200, token)
            reply = client.kernels.kernels_api_client.list_kernel_session_output(q)
            names.extend(f.file_name for f in reply.files)
            token = reply.next_page_token
            if not token:
                break
    assert Counter(leaves)==Counter(Path(n).name for n in names) and len(names)==len(set(names))
    (root/"files.txt").write_text("".join(n+"\n" for n in sorted(names)))
    print(kernel,len(names), "files",flush=True)
    token = None
    while True:
        _, token = api.kernels_output(kernel, str(root), file_pattern=ALLOW, quiet=True, page_size=200, page_token=token)
        if not token:
            break
    assert all((root/n).is_file() for n in names if re.match(ALLOW,n))


if __name__ == "__main__":
    retrieve(Path(sys.argv[1]), sys.argv[2], int(sys.argv[3]) if len(sys.argv)>3 else 1)
