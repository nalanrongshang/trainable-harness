import unittest
from calculator import average


class AverageTest(unittest.TestCase):
    def test_numbers(self):
        self.assertEqual(average([8, 15, 22]), 15)

    def test_empty(self):
        self.assertEqual(average([]), 0)


if __name__ == "__main__":
    unittest.main()
