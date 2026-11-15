import pandas as pd
from taxsyn_fl.clients import assign_clients

def test_hash_office_persistent_across_years():
    df=pd.DataFrame({'tax_unit_id':[1,1,2,2],'tax_year':[2019,2020,2019,2020],'state':['CA','CA','TX','TX']})
    c=assign_clients(df,'office25_hash')
    assert c.iloc[0]==c.iloc[1]
    assert c.iloc[2]==c.iloc[3]
