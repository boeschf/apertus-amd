"""Owned e242 apply/AST/metadata/math checks; never import Torch or Triton."""
import math
def test_analytic_full_input_and_row_probability_gradients():
    def value(a,b,p):return (.5+(a-1)/(1+abs(a-1)))*b*p
    epsilon=1e-6
    for a in (-3.,-1.,0.,1.,2.,4.):
        for b in (-2.,0.,3.):
            for p in (-0.,0.,.25,1.,1.5):
                gate=.5+(a-1)/(1+abs(a-1));analytic=(b*p/(1+abs(a-1))**2,gate*p,gate*b)
                point=[a,b,p]
                for index,gradient in enumerate(analytic):
                    plus=point.copy();minus=point.copy();plus[index]+=epsilon;minus[index]-=epsilon
                    observed=(value(*plus)-value(*minus))/(2*epsilon)
                    assert math.isclose(observed,gradient,rel_tol=3e-6,abs_tol=5e-6)
    # Row probability gradient is the complete feature reduction, independent of p.
    row=[(-1.,2.,.25),(1.,-3.,2.),(2.,1.,-.5)]
    contributions=[(.5+(a-1)/(1+abs(a-1)))*b*g for a,b,g in row]
    def total(probability):return sum(value(a,b,probability)*g for a,b,g in row)
    observed=(total(.3+epsilon)-total(.3-epsilon))/(2*epsilon)
    assert math.isclose(observed,sum(contributions),rel_tol=1e-8,abs_tol=1e-8)
