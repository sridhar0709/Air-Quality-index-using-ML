import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error

FEATURES = ["PM2.5","PM10","NO2","SO2","CO","O3","Temperature","Humidity"]

def sample():
    rng=np.random.default_rng(1207)
    x=pd.DataFrame(rng.uniform(size=(500,8))*[160,240,80,40,5,100,45,100],columns=FEATURES)
    x["AQI"]=(x["PM2.5"]*1.25+x.PM10*.28+x.NO2*.25+x.O3*.12+rng.normal(0,8,len(x))).clip(lower=0)
    return x.round(2)

def evaluate(data):
    keys=FEATURES+["AQI"]
    if not set(keys)<=set(data):
        raise ValueError("Missing columns: "+", ".join(k for k in keys if k not in data))
    df=data[keys].apply(pd.to_numeric,errors="coerce")
    if not 50<=len(df)<=50000 or not np.isfinite(df.values).all():
        raise ValueError("Provide 50 to 50,000 complete numeric rows.")
    if (df.drop(columns="Temperature")<0).any().any() or (df.Humidity>100).any():
        raise ValueError("Humidity must be 0–100. Only temperature can be negative.")
    cut=int(len(df)*.8)
    train,test=df.iloc[:cut],df.iloc[cut:]
    model=RandomForestRegressor(n_estimators=80,min_samples_leaf=3,random_state=42)
    model.fit(train[FEATURES],train.AQI)
    result=pd.DataFrame({"Observed":test.AQI,"Estimated":model.predict(test[FEATURES]),"Baseline":train.AQI.median()})
    loss=[mean_absolute_error(result.Observed,result[k]) for k in ("Estimated","Baseline")]
    return result,loss,pd.Series(model.feature_importances_,index=FEATURES)
