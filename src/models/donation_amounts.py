"""Donation size distribution (10% sample of 4.86M DonorsChoose donations) to set the campaign ask ladder."""
import sys, numpy as np, pandas as pd
d = pd.read_csv(sys.argv[1]); a = d.amount[d.amount > 0]
print("n", len(a), "quantiles:", a.quantile([.1,.25,.5,.75,.9,.95]).round(2).to_dict())
print("share of donations at common round amounts:", {k: round((a==k).mean(),3) for k in [5,10,20,25,50,100]})
print("share of $ raised by size band:", (a.groupby(pd.cut(a,[0,10,25,50,100,250,1e9])).sum()/a.sum()).round(3).to_dict())
