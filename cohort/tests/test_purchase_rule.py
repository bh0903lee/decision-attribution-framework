"""Purchase rule: buy only if the lower end of the EVSI interval exceeds price plus tolerance."""
import sys, unittest
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))
from cohort_analysis.model import PolicyPair

class ZeroValueMeasurement(unittest.TestCase):
    def test_worthless_measurement_is_not_bought_at_price_zero(self):
        # Every posterior action is the top of the order set, so the true EVSI is 0; the truncated point EVSI is not.
        pair = PolicyPair([1500] * 6, production=True); d = pair.score()
        for name in ('P', 'N'):
            self.assertFalse(pair.purchase(name, 0.), (name, d[name]['evsi_interval']))
            self.assertLessEqual(d[name]['evsi_interval'][0], d[name]['tolerance'])

    def test_valuable_measurement_is_still_bought(self):
        pair = PolicyPair([3, 9, 1, 14, 2, 8], production=True); d = pair.score()
        self.assertTrue(any(pair.purchase(n, 0.) for n in ('P', 'N')), {n: d[n]['evsi_interval'] for n in ('P', 'N')})
        for n in ('P', 'N'):
            self.assertFalse(pair.purchase(n, d[n]['evsi'] + 1.))  # nonincreasing in price

if __name__ == '__main__':
    unittest.main()
