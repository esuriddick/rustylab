#-----------------------------------------------------------------------------#
# ---- INSTALLED MODULES
#-----------------------------------------------------------------------------#
import pytest
from rustylab import special as rl
from scipy import special as sc

#-----------------------------------------------------------------------------#
# ---- CONFIGURATION
#-----------------------------------------------------------------------------#
abs_thresh = 1e-15
rel_thresh = 1e-12

#-----------------------------------------------------------------------------#
# ---- GAMMA(x)
#-----------------------------------------------------------------------------#
class Testgamma:
    def test_one(self):
        value = rl.gamma(0.2)
        assert(value) == pytest.approx(sc.gamma(0.2), abs = abs_thresh, rel = rel_thresh)
        
    def test_two(self):
        value = rl.gamma(20)
        assert(value) == pytest.approx(sc.gamma(20), abs = abs_thresh, rel = rel_thresh)
        
    def test_three(self):
        value = rl.gamma(30)
        assert(value) == pytest.approx(sc.gamma(30), abs = abs_thresh, rel = rel_thresh)

#-----------------------------------------------------------------------------#
# ---- LGAMMA(x)
#-----------------------------------------------------------------------------#
class Testlgamma:
    def test_one(self):
        value = rl.lgamma(0.2)
        assert(value) == pytest.approx(sc.gammaln(0.2), abs = abs_thresh, rel = rel_thresh)
        
    def test_two(self):
        value = rl.lgamma(20)
        assert(value) == pytest.approx(sc.gammaln(20), abs = abs_thresh, rel = rel_thresh)
        
    def test_three(self):
        value = rl.lgamma(30)
        assert(value) == pytest.approx(sc.gammaln(30), abs = abs_thresh, rel = rel_thresh)

#-----------------------------------------------------------------------------#
# ---- BETA(a, b)
#-----------------------------------------------------------------------------#
class Testbeta:
    def test_one(self):
        value = rl.beta(1, 20)
        assert(value) == pytest.approx(sc.beta(1, 20), abs = abs_thresh, rel = rel_thresh)
        
    def test_two(self):
        value = rl.beta(175, 200)
        assert(value) == pytest.approx(sc.beta(175, 200), abs = abs_thresh, rel = rel_thresh)
        
    def test_three(self):
        value = rl.beta(5, 3)
        assert(value) == pytest.approx(sc.beta(35, 30), abs = abs_thresh, rel = rel_thresh)

#-----------------------------------------------------------------------------#
# ---- FACTORIAL(n)
#-----------------------------------------------------------------------------#
class Testfactorial:
    def test_one(self):
        value = int(rl.factorial(10))
        assert(value) == pytest.approx(sc.factorial(10), abs = abs_thresh, rel = rel_thresh)
        
    def test_two(self):
        value = int(rl.factorial(30))
        assert(value) == pytest.approx(sc.factorial(30), abs = abs_thresh, rel = rel_thresh)
        
    def test_three(self):
        value = int(rl.factorial(5))
        assert(value) == pytest.approx(sc.factorial(5), abs = abs_thresh, rel = rel_thresh)