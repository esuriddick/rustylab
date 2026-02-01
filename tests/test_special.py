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
# ---- GAMMAINC(s, x, regularized)
#-----------------------------------------------------------------------------#
class Testgammainc_reg:
    def test_one(self):
        value = rl.gammainc(0.1, 0.5)
        assert(value) == pytest.approx(sc.gammainc(0.1, 0.5), abs = abs_thresh, rel = rel_thresh)
        
    def test_two(self):
        value = rl.gammainc(5, 1000)
        assert(value) == pytest.approx(sc.gammainc(5, 1000), abs = abs_thresh, rel = rel_thresh)
        
    def test_three(self):
        value = rl.gammainc(1.5, 2.5)
        assert(value) == pytest.approx(sc.gammainc(1.5, 2.5), abs = abs_thresh, rel = rel_thresh)

    def test_four(self):
        value = rl.gammainc(0.1, 1)
        assert(value) == pytest.approx(sc.gammainc(0.1, 1), abs = abs_thresh, rel = rel_thresh)

    def test_five(self):
        value = rl.gammainc(0.1, 0)
        assert(value) == pytest.approx(sc.gammainc(0.1, 0), abs = abs_thresh, rel = rel_thresh)

    def test_six(self):
        value = rl.gammainc(0.5, 0)
        assert(value) == pytest.approx(sc.gammainc(0.5, 0), abs = abs_thresh, rel = rel_thresh)

    def test_seven(self):
        value = rl.gammainc(1.0, 0)
        assert(value) == pytest.approx(sc.gammainc(1.0, 0), abs = abs_thresh, rel = rel_thresh)

    def test_eight(self):
        value = rl.gammainc(2.0, 1e-6)
        assert(value) == pytest.approx(sc.gammainc(2.0, 1e-6), abs = abs_thresh, rel = rel_thresh)

    def test_nine(self):
        value = rl.gammainc(5.0, 1e-6)
        assert(value) == pytest.approx(sc.gammainc(5.0, 1e-6), abs = abs_thresh, rel = rel_thresh)

    def test_ten(self):
        value = rl.gammainc(100, 100)
        assert(value) == pytest.approx(sc.gammainc(100, 100), abs = abs_thresh, rel = rel_thresh)

    def test_eleven(self):
        value = rl.gammainc(1000, 1000)
        assert(value) == pytest.approx(sc.gammainc(1000, 1000), abs = abs_thresh, rel = rel_thresh)

    def test_twelve(self):
        value = rl.gammainc(2.0, 1e6)
        assert(value) == pytest.approx(sc.gammainc(2.0, 1e6), abs = abs_thresh, rel = rel_thresh)

    def test_thirteen(self):
        value = rl.gammainc(5.0, 1e6)
        assert(value) == pytest.approx(sc.gammainc(5.0, 1e6), abs = abs_thresh, rel = rel_thresh)

    def test_fourteen(self):
        value = rl.gammainc(1.0, 1.0)
        assert(value) == pytest.approx(sc.gammainc(1.0, 1.0), abs = abs_thresh, rel = rel_thresh)

    def test_fifteen(self):
        value = rl.gammainc(1.0, 10.0)
        assert(value) == pytest.approx(sc.gammainc(1.0, 10.0), abs = abs_thresh, rel = rel_thresh)

class Testgammainc_nonreg:
    def test_one(self):
        value = rl.gammainc(0.1, 0.5, False)
        assert(value) == pytest.approx(sc.gammainc(0.1, 0.5) * sc.gamma(0.1), abs = abs_thresh, rel = rel_thresh)
        
    def test_two(self):
        value = rl.gammainc(5, 1000, False)
        assert(value) == pytest.approx(sc.gammainc(5, 1000) * sc.gamma(5), abs = abs_thresh, rel = rel_thresh)
        
    def test_three(self):
        value = rl.gammainc(1.5, 2.5, False)
        assert(value) == pytest.approx(sc.gammainc(1.5, 2.5) * sc.gamma(1.5), abs = abs_thresh, rel = rel_thresh)

    def test_four(self):
        value = rl.gammainc(0.1, 1, False)
        assert(value) == pytest.approx(sc.gammainc(0.1, 1)* sc.gamma(0.1), abs = abs_thresh, rel = rel_thresh)

    def test_five(self):
        value = rl.gammainc(0.1, 0, False)
        assert(value) == pytest.approx(sc.gammainc(0.1, 0)* sc.gamma(0.1), abs = abs_thresh, rel = rel_thresh)

    def test_six(self):
        value = rl.gammainc(0.5, 0), False
        assert(value) == pytest.approx(sc.gammainc(0.5, 0)* sc.gamma(0.5), abs = abs_thresh, rel = rel_thresh)

    def test_seven(self):
        value = rl.gammainc(1.0, 0, False)
        assert(value) == pytest.approx(sc.gammainc(1.0, 0)* sc.gamma(1.0), abs = abs_thresh, rel = rel_thresh)

    def test_eight(self):
        value = rl.gammainc(2.0, 1e-6, False)
        assert(value) == pytest.approx(sc.gammainc(2.0, 1e-6)* sc.gamma(2.0), abs = abs_thresh, rel = rel_thresh)

    def test_nine(self):
        value = rl.gammainc(5.0, 1e-6, False)
        assert(value) == pytest.approx(sc.gammainc(5.0, 1e-6)* sc.gamma(5.0), abs = abs_thresh, rel = rel_thresh)

    def test_ten(self):
        value = rl.gammainc(100, 100, False)
        assert(value) == pytest.approx(sc.gammainc(100, 100)* sc.gamma(100), abs = abs_thresh, rel = rel_thresh)

    def test_eleven(self):
        value = rl.gammainc(1000, 1000, False)
        assert(value) == pytest.approx(sc.gammainc(1000, 1000)* sc.gamma(1000), abs = abs_thresh, rel = rel_thresh)

    def test_twelve(self):
        value = rl.gammainc(2.0, 1e6, False)
        assert(value) == pytest.approx(sc.gammainc(2.0, 1e6)* sc.gamma(2.0), abs = abs_thresh, rel = rel_thresh)

    def test_thirteen(self):
        value = rl.gammainc(5.0, 1e6, False)
        assert(value) == pytest.approx(sc.gammainc(5.0, 1e6)* sc.gamma(5.0), abs = abs_thresh, rel = rel_thresh)

    def test_fourteen(self):
        value = rl.gammainc(1.0, 1.0, False)
        assert(value) == pytest.approx(sc.gammainc(1.0, 1.0)* sc.gamma(1.0), abs = abs_thresh, rel = rel_thresh)

    def test_fifteen(self):
        value = rl.gammainc(1.0, 10.0, False)
        assert(value) == pytest.approx(sc.gammainc(1.0, 10.0)* sc.gamma(1.0), abs = abs_thresh, rel = rel_thresh)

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
        assert(value) == pytest.approx(sc.beta(5, 3), abs = abs_thresh, rel = rel_thresh)

#-----------------------------------------------------------------------------#
# ---- BETAINC(a, b, x, regularized)
#-----------------------------------------------------------------------------#
class Testbetainc_reg:
    def test_one(self):
        value = rl.betainc(1, 20, 0.1)
        assert(value) == pytest.approx(sc.betainc(1, 20, 0.1), abs = abs_thresh, rel = rel_thresh)
        
    def test_two(self):
        value = rl.betainc(1.5, 5, 0.765)
        assert(value) == pytest.approx(sc.betainc(1.5, 5, 0.765), abs = abs_thresh, rel = rel_thresh)
        
    def test_three(self):
        value = rl.betainc(20, 1, 0.5)
        assert(value) == pytest.approx(sc.betainc(20, 1, 0.5), abs = abs_thresh, rel = rel_thresh)

class Testbetainc_nonreg:
    def test_one(self):
        value = rl.betainc(1, 20, 1, False)
        assert(value) == pytest.approx(sc.beta(1, 20), abs = abs_thresh, rel = rel_thresh)
        
    def test_two(self):
        value = rl.betainc(1.5, 5, 1, False)
        assert(value) == pytest.approx(sc.beta(1.5, 5), abs = abs_thresh, rel = rel_thresh)
        
    def test_three(self):
        value = rl.betainc(20, 1, 1, False)
        assert(value) == pytest.approx(sc.beta(20, 1), abs = abs_thresh, rel = rel_thresh)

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