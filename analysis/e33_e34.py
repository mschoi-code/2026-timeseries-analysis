"""Rebuild paired forecast adjustments and the publication-lag sensitivity table."""
from pathlib import Path
import sys
from unittest.mock import patch

import numpy as np
import pandas as pd

OUT = Path(__file__).resolve().parent
sys.path.append(str(OUT.parent / "sarimax_etc/scripts"))
import realtime as rt

seasonal = rt.extend_marr


def recent_growth(known, end):
    series = seasonal(known, end)
    past = series.loc[:known]
    ratio = past.iloc[-12:].sum() / past.iloc[-24:-12].sum()
    series.loc[series.index > known] *= ratio
    return series


def actual_marriages(known, end):
    return rt.m.marr.loc[:end]


def forecasts():
    rows = []
    base = dict(name="base", spec=rt.D1, calendar=False)
    marriage = dict(base, name="marriage", kind="win", lo=9, hi=32)
    for start in rt.BLOCKS.values():
        rb = rm = None
        for o in pd.date_range(start, periods=20, freq="MS"):
            fitted, b = rt.path(None, base, o, res0=rb)
            if rb is None:
                rb = fitted
            fitted, s = rt.path(None, marriage, o, res0=rm)
            if rm is None:
                rm = fitted
            frame = pd.DataFrame(dict(base=b, seasonal=s, actual=rt.level[b.index]))
            for label, fill in [('growth', recent_growth), ('oracle', actual_marriages)]:
                with patch.object(rt, 'extend_marr', fill):
                    _, frame[label] = rt.path(None, marriage, o, res0=rm)
                np.testing.assert_allclose(frame[label].iloc[:7], s.iloc[:7], atol=1e-6,rtol=0)
            rows.append(frame.rename_axis('target').reset_index().assign(start=start,origin=o,h=range(1,13)))
    return pd.concat(rows,ignore_index=True)


def summarize(paths):
    rows = []
    for start, block in paths.groupby('start'):
        for label, s in [('all',block), ('1-7',block[block.h<=7]), ('8-12',block[block.h>7])]:
            need = s.actual-s.base
            change = s.seasonal-s.base
            wrong = need*change<0
            overshot = (need*change>0)&(change.abs()>2*need.abs())
            row=dict(start=start,horizon=label,n=len(s),needed=need.mean(),adjustment=change.mean(),
                     wrong_direction=wrong.sum(),harmful_overshoot=overshot.sum(),
                     improved=((need-change).abs()<need.abs()).sum())
            for method in ['seasonal','growth','oracle']:
                row[method+'_gain']=((need.abs()-(s.actual-s[method]).abs())/s.actual*100).mean()
            rows.append(row)
    return pd.DataFrame(rows)


if __name__=='__main__':
    data=OUT/'e33_e34_paths.csv'
    if '--summary-only' not in sys.argv:
        forecasts().to_csv(data,index=False)
    result=summarize(pd.read_csv(data))
    result.to_csv(OUT/'e33_e34_summary.csv',index=False)
    print(result.round(2).to_string(index=False))
