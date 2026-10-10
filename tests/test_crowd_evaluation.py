import unittest
try:
    from crowd_detection.evaluate_crowd_pilot import score_image
except ModuleNotFoundError:
    raise unittest.SkipTest('Optional NumPy required')


class CrowdEvaluationTests(unittest.TestCase):
    def test_duplicate_and_ignore_do_not_inflate_recall(self):
        row=dict(id='sample',full=[[0,0,10,10]],ignore=[[20,0,30,10]],
                 predictions=[[0,0,10,10,.9,0],[0,0,10,10,.8,0],[20,0,30,10,.7,0]])
        result=score_image(row)
        self.assertEqual((result['tp'],result['fp'],result['ignored'],result['duplicates']),(1,1,1,1))

    def test_overlapping_people_need_two_distinct_matches(self):
        row=dict(id='sample',full=[[0,0,10,10],[4,0,14,10]],ignore=[],predictions=[[0,0,10,10,.9,0]])
        self.assertEqual(score_image(row)['recovered_pairs'],0)
        row['predictions'].append([4,0,14,10,.8,0])
        self.assertEqual(score_image(row)['recovered_pairs'],1)
