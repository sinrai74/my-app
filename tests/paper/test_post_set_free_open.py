import unittest
import x_post_set as x


class TestFreeOpen(unittest.TestCase):
    def test_time(self):
        d = {"all_danger": [{"close_time": "15:02"}], "all_manshuu": [{"close_time": "20:37"}, {"close_time": ""}]}
        self.assertEqual(x.free_open_time(d), "21:00")

    def test_none(self):
        self.assertIsNone(x.free_open_time({}))
        self.assertIn("最後のレース", x.free_open_notice({}))


if __name__ == "__main__":
    unittest.main()
