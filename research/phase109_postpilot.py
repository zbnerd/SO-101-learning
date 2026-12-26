"""Map the frozen pilot cohort to the existing 9u diagnostic storage split."""
from phase109_posture import SPEC, main as run
from phase09_expert import unique_split


def main(index):
    for item in SPEC['pilot']:
        assert item['split']=='posture_pilot'
        item['split'] = 'diagnostic'
        unique_split([dict(item,id=str(item['seed']),placement=item['scene'],lineage=item['scene'])])
    run(index)
