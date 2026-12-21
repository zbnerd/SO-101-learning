"""Unit and integrity tests on historical 9y-a,c tables. No simulation or controllers."""
import json
from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/"research"))
import phase09_pitch_ygates as audit


class HistoricalGates(unittest.TestCase):
    def test_boolean_residual_is_not_a_tracker(self):
        rows = [{"seed":"s1", "reject":"track|uncertain"}, {"seed":"s2","reject":"uncertain"}]
        result = {x["removed"]:x for x in audit.joint_table(rows)}
        self.assertEqual(len(result), 4)
        self.assertEqual(result["uncertain"]["seeds"], "s2")
        self.assertEqual(result["track|uncertain"]["exact_match"], 1)
        self.assertEqual(result["track|uncertain"]["clear_flags"], 2)

    def test_ambiguous_record_rejected(self):
        with self.assertRaises(ValueError):
            audit.index([dict(seed="s")] * 2, "seed")

    def test_archive_scope_and_physical_matches(self):
        self.assertEqual(audit.ARCHIVE["09-fusion"], "x-dev/trials.csv")
        self.assertEqual(audit.ARCHIVE["09-pitch"], "development/trials.csv")
        files, stops = audit.read_archive()
        self.assertEqual(len({r["source"] for r in files}), len(files))
        self.assertEqual(len({(r["source"], r["record"]) for r in stops}), len(stops))
        cases, *_ = audit.evidence()
        audit.verify_links(stops, cases)
        item = next(x for x in stops if x["mask_evidence"]=="9s replay")
        item["initial"] = "corrupted"
        with self.assertRaises(ValueError):
            audit.verify_links(stops, cases)

    def test_release_results(self):
        cases, detail, joint, shadow = audit.evidence()
        summary = json.loads((audit.OUT/"summary.json").read_text())
        metrics = audit.metrics(cases, detail)
        self.assertEqual(summary["replay"], metrics)
        self.assertEqual((len(cases),len(detail),len(joint)), (31,150,32))
        self.assertEqual(metrics["sole_single_pixel"], 0)
        self.assertEqual(metrics["concurrent_single_pixel"], 1)
        self.assertEqual(metrics["retry_failures"], ["3802028","3804004"])
        self.assertEqual(metrics["cube"]["track_changes"], 0)
        self.assertTrue(any(r["destination_result"]=="clear" and r["bin_status"]=="occluded" for r in detail))
        counts = {r["rule"]:r["flags_cleared"] for r in shadow}
        self.assertEqual((counts["no_halo"], counts["one_pixel"], counts["orphan_off"]), (11,0,0))
        self.assertEqual(next(x["clear_flags"] for x in joint if x["removed"]=="occluded"), 7)
        subset = audit.regression(cases)
        self.assertEqual(len(subset), 23*7)
        self.assertEqual({r["seed"] for r in subset if r["select_ok"]=="1"}, {"3804004"})
        self.assertEqual(sum(int(r["complete"]) for r in subset), 0)


if __name__ == "__main__":
    unittest.main()
