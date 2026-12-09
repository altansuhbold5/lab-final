from pathlib import Path

data_dir = Path(__file__).resolve().parent

def display(value):
    print(value.to_string())

import math, time
import numpy as np
import pandas as pd
from itertools import combinations
from collections import Counter

pd.set_option("display.width", 150)
pd.set_option("display.max_columns", 30)
np.random.seed(42)

raw = pd.read_csv(data_dir / "cap_sales_raw.csv", dtype=str, keep_default_na=False)
raw_c = pd.read_csv(data_dir / "cap_customers_raw.csv", dtype=str, keep_default_na=False)
items_src = pd.read_csv(data_dir / "cap_items.csv")
stores_src = pd.read_csv(data_dir / "cap_stores.csv")

MISSING = {"", "N/A", "-", "?"}
missing_counts = raw.isin(MISSING).sum()
t1 = pd.DataFrame({
    "missing_token": missing_counts,
    "missing_pct": (missing_counts / len(raw) * 100).round(2),
    "unique": raw.nunique(),
})
profile_columns = ["item", "payment", "store_id"]
display(t1)
print("Хэмжээс:", raw.shape)
print("Давхар мөр:", raw.duplicated().sum())
display(t1.loc[profile_columns, ["unique"]])

s = raw.copy()
item_map = dict(zip(items_src["item"].str.strip().str.lower(), items_src["item"]))
pay_map = {"бэлэн": "Бэлэн", "belen": "Бэлэн", "карт": "Карт", "card": "Карт", "qr": "QR"}

print("Төлбөрийн анхны хувилбарууд:", s["payment"].unique().tolist())
s["item"] = s["item"].str.strip().str.lower().map(item_map)
s["store_id"] = s["store_id"].str.strip().str.upper()
customer_ids = s["customer_id"].str.strip().str.upper()
s["customer_id"] = customer_ids.mask(customer_ids.isin(MISSING))
s["payment"] = s["payment"].str.strip().str.lower().map(pay_map)
t2 = pd.DataFrame({
    "Өмнө": t1.loc[profile_columns, "unique"],
    "Дараа": s[profile_columns].nunique(),
})
unmapped_items = s["item"].isna().sum()
missing_customer_ids = s["customer_id"].isna().sum()
display(t2)
print("Танигдаагүй бараа:", unmapped_items)
print("Хоосон customer_id:", missing_customer_ids)
assert unmapped_items == 0 and s["payment"].notna().all()
assert s["store_id"].isin(stores_src["store_id"]).all()

s["unit_price"] = pd.to_numeric(s["unit_price"].str.replace(",", "", regex=False).str.strip(), errors="coerce")
s["qty"] = pd.to_numeric(s["qty"].str.strip().str.replace(r"\s*ш$", "", regex=True), errors="coerce")
date_text = s["date"].str.strip()
iso_dates = pd.to_datetime(date_text, format="%Y-%m-%d", errors="coerce")
slash_dates = pd.to_datetime(date_text, format="%d/%m/%Y", errors="coerce")
dot_dates = pd.to_datetime(date_text, format="%Y.%m.%d", errors="coerce")
s["date"] = iso_dates.fillna(slash_dates).fillna(dot_dates)

converted = s[["date", "qty", "unit_price"]]
t3 = pd.DataFrame({"dtype": converted.dtypes.astype(str), "null": converted.isna().sum()})
display(t3)

q = s["qty"].dropna()
q1, q3 = q.quantile([0.25, 0.75])
iqr = q3 - q1
lower, upper = q1 - 1.5 * iqr, q3 + 1.5 * iqr
iqr_outliers = (q < lower) | (q > upper)
z_scores = (q - q.mean()) / q.std(ddof=0)
qty_limit = 6
normal_iqr_count = (iqr_outliers & q.between(1, qty_limit)).sum()

t4 = pd.DataFrame({
    "арга": ["IQR", "z-score", "Домэйн дүрэм"],
    "тоо": [iqr_outliers.sum(), z_scores.abs().gt(3).sum(), q.gt(qty_limit).sum()],
})
display(q.value_counts().sort_index().rename("тоо"))
display(t4)
print(f"IQR-ийн хил: [{lower}, {upper}]")
print("Тоо хэмжээний дээд босго:", qty_limit)
print("IQR-ээр тэмдэглэгдсэн хэвийн мөр:", normal_iqr_count)

n0 = len(s)
s = s.drop_duplicates().copy()
n_duplicates = n0 - len(s)
invalid_rows = pd.DataFrame({
    "Огнооны алдаа": s["date"].isna(),
    "qty <= 0": s["qty"].le(0),
    "qty хоосон": s["qty"].isna(),
    f"qty > {qty_limit}": s["qty"].gt(qty_limit),
})
t5 = pd.concat([pd.Series({"Эхний мөр": n0, "Давхар": n_duplicates}), invalid_rows.sum()]).rename_axis("үзүүлэлт").to_frame("тоо")
s = s.loc[~invalid_rows.any(axis=1)].copy()
display(t5)
print("Үлдсэн мөр:", len(s))

s["month"] = s["date"].dt.strftime("%Y-%m")
bad_price = s["unit_price"].isna() | s["unit_price"].le(0)
n_price_bad = bad_price.sum()
s["unit_price"] = s["unit_price"].mask(bad_price)
group_median = s.groupby(["item", "store_id", "month"])["unit_price"].transform("median")
item_median = s.groupby("item")["unit_price"].transform("median")
s["unit_price"] = s["unit_price"].fillna(group_median).fillna(item_median)

list_price = s["item"].map(items_src.set_index("item")["unit_price"])
price_mismatch = s["unit_price"].notna() & list_price.notna() & s["unit_price"].ne(list_price)
price_differences = s.loc[price_mismatch, ["item", "store_id", "month", "unit_price"]].assign(
    list_price=list_price.loc[price_mismatch]
)
price_groups = price_differences.value_counts().rename("тоо").reset_index()
t6 = pd.Series({
    "Дутуу эсвэл буруу үнэ": n_price_bad,
    "Үлдсэн NaN": s["unit_price"].isna().sum(),
    "Жагсаалтын үнээс зөрсөн мөр": price_mismatch.sum(),
}).rename_axis("үзүүлэлт").to_frame("тоо")
display(t6)
display(price_groups)

sales = s.reset_index(drop=True)

cu = raw_c.drop_duplicates().copy()
n_customer_duplicates = len(raw_c) - len(cu)
cu["customer_id"] = cu["customer_id"].str.strip().str.upper()
gender_map = {"эр": "Эр", "m": "Эр", "эм": "Эм", "f": "Эм"}
cu["gender"] = cu["gender"].str.strip().str.lower().map(gender_map)

for column in ["age", "income"]:
    cu[column] = pd.to_numeric(cu[column].str.strip(), errors="coerce")

bad_age = cu["age"].lt(10) | cu["age"].gt(100)
income_unit_error = cu["income"].gt(100_000)
cu["age"] = cu["age"].mask(bad_age)
cu["income"] = cu["income"].mask(income_unit_error, cu["income"] / 1000)

filled_counts = {}
for column in ["age", "income"]:
    missing_before = cu[column].isna().sum()
    occupation_median = cu.groupby("occupation")[column].transform("median")
    cu[column] = cu[column].fillna(occupation_median)
    filled_counts[column] = missing_before - cu[column].isna().sum()

cu["age"] = cu["age"].round().astype(int)
customers = cu.reset_index(drop=True)
sales_customer_ids = set(sales["customer_id"].dropna())
unknown_ids = sales_customer_ids.difference(customers["customer_id"])
t7 = pd.Series({
    "Эхний мөр": len(raw_c),
    "Давхар": n_customer_duplicates,
    "Буруу нас": bad_age.sum(),
    "Орлогын нэгжийн алдаа": income_unit_error.sum(),
    "Нас нөхсөн": filled_counts["age"],
    "Орлого нөхсөн": filled_counts["income"],
    "Хүйсийн төрөл": customers["gender"].nunique(),
}).rename_axis("үзүүлэлт").to_frame("тоо")
display(t7)
print("Танигдсан ялгаатай customer_id:", len(sales_customer_ids))
print("Лавлахад олдоогүй customer_id:", sorted(unknown_ids))
assert customers["customer_id"].is_unique
assert customers[["age", "income", "gender"]].notna().all().all()
assert not unknown_ids

sales.to_csv(data_dir / "sales_clean.csv", index=False, encoding="utf-8")
customers.to_csv(data_dir / "customers_clean.csv", index=False, encoding="utf-8")
print("хадгалсан:", len(sales), "борлуулалтын мөр,", len(customers), "харилцагч")

m = sales.merge(items_src.rename(columns={"unit_price":"list_price"}), on="item", how="left", validate="many_to_one").merge(stores_src, on="store_id", how="left", validate="many_to_one").merge(customers.rename(columns={"city":"customer_city"}), on="customer_id", how="left", validate="many_to_one")
m["revenue"] = m.qty * m.unit_price
m["profit"] = m.qty * (m.unit_price - m.unit_cost)
assert len(m) == len(sales)
t8 = pd.Series({"Мөр":len(m), **m[["category","city","occupation"]].isna().sum().to_dict(), "Орлого":m.revenue.sum(), "Ашиг":m.profit.sum()})
display(t8)

known = m.dropna(subset=["customer_id"]).assign(beer=lambda x: x.item.eq("Пиво"))
cm = known.groupby("customer_id").agg(total_spend=("revenue","sum"), n_receipts=("receipt_id","nunique"), age=("age","first"), income=("income","first"), occupation=("occupation","first"), city=("customer_city","first"), beer=("beer","max"))
cm["beer"] = cm.beer.astype(int)
def chi_square(a, b):
    observed = pd.crosstab(a, b)
    expected = np.outer(observed.sum(axis=1), observed.sum()) / observed.to_numpy().sum()
    chi2 = (((observed.to_numpy()-expected)**2)/expected).sum()
    dof = (observed.shape[0]-1)*(observed.shape[1]-1)
    v = np.sqrt(chi2/(observed.to_numpy().sum()*min(np.array(observed.shape)-1)))
    return observed, expected, chi2, dof, v
corr = cm[["age","income","total_spend","n_receipts"]].corr()
observed, expected, chi2, dof, v = chi_square(cm.occupation, cm.beer)
display(corr.round(3))
display(observed)
print(f"chi2={chi2:.3f}, dof={dof}, V={v:.3f}, H0: {'няцаана' if chi2>9.49 else 'няцаах үндэсгүй'}")

rng = np.random.default_rng(7)
order = rng.permutation(len(cm))
split = int(.8 * len(cm))
train, test = cm.iloc[order[:split]].copy(), cm.iloc[order[split:]].copy()
def fit_minmax(x):
    return x.min(), x.max()
def apply_minmax(x, low, high):
    return (x-low)/(high-low or 1)
def fit_zscore(x):
    return x.mean(), x.std(ddof=0)
def apply_zscore(x, mean, std):
    return (x-mean)/(std or 1)
def fit_decimal(x):
    return (math.ceil(math.log10(max(1, x.abs().max()))),)
def apply_decimal(x, j):
    return x/10**j
methods = {"minmax": (fit_minmax,apply_minmax), "zscore": (fit_zscore,apply_zscore), "decimal": (fit_decimal,apply_decimal)}
for name,(fit,apply) in methods.items():
    params = fit(train.income)
    for frame in (train,test):
        frame[name] = apply(frame.income,*params)
t10 = train[list(methods)].agg(["min","max","median"]).T
display(t10.round(3))
print("Test хязгаараас гарсан:", (~test.minmax.between(0,1)).sum())

width_edges = np.linspace(train.age.min(), train.age.max(), 5)
freq_edges = train.age.quantile([0,.25,.5,.75,1]).to_numpy()
age_edges = [-np.inf, 29, 44, 59, np.inf]
age_labels = ["Залуу","Дундаж","Ахимаг","Тэтгэвэр"]
income_edges = [-np.inf, *train.income.quantile([1/3,2/3]), np.inf]
income_labels = ["Бага","Дунд","Өндөр"]
bins = {"width":(width_edges,None),"freq":(freq_edges,None),"age_g":(age_edges,age_labels),"income_g":(income_edges,income_labels)}
for name,(edges,labels) in bins.items():
    field = "income" if name=="income_g" else "age"
    for frame in (train,test):
        frame[name] = pd.cut(frame[field], edges, labels=labels, include_lowest=True, duplicates="drop")
    print(name, edges, "test NaN:", test[name].isna().sum())
    display(train[name].value_counts(sort=False))
t11 = pd.DataFrame({name:train[name].value_counts(sort=False).to_numpy() for name in ("width","freq")})

def keyed(frame, key):
    return frame.reset_index(drop=True).assign(**{key:np.arange(1,len(frame)+1)})
dim_date = keyed(m[["date","month"]].drop_duplicates().sort_values("date"),"date_id")
dim_date["date_key"] = dim_date.date.dt.strftime("%Y%m%d").astype(int)
dim_date["quarter"] = dim_date.date.dt.quarter
dim_date["weekday"] = dim_date.date.dt.dayofweek
dim_date["is_weekend"] = dim_date.weekday.ge(5)
dim_date["is_tsagaan_sar"] = dim_date.date.between("2026-02-06","2026-02-17")
dim_item = keyed(items_src.rename(columns={"unit_price":"list_price"}),"item_key")
dim_store = keyed(stores_src,"store_key")
dim_customer = keyed(customers.rename(columns={"city":"customer_city"}),"customer_key")
dim_customer = pd.concat([pd.DataFrame([{"customer_id":"Үл мэдэгдэх","occupation":"Үл мэдэгдэх","customer_key":0}]),dim_customer],ignore_index=True)
dim_payment = keyed(m[["payment"]].drop_duplicates(),"payment_key")
dimensions = {"date_key":(dim_date,"date"),"item_key":(dim_item,"item"),"store_key":(dim_store,"store_id"),"customer_key":(dim_customer,"customer_id"),"payment_key":(dim_payment,"payment")}
fact = m[["line_id","receipt_id","qty","unit_price","revenue","profit"]].copy()
for key,(dim,natural) in dimensions.items():
    ids = m[natural].map(dim.set_index(natural)[key])
    fact[key] = (ids.fillna(0) if key=="customer_key" else ids).astype(int)
t12 = pd.Series({"Мөр":len(fact),"Давхардсан line_id":fact.line_id.duplicated().sum(), **{key:(~fact[key].isin(dim[key])).sum() for key,(dim,_) in dimensions.items()}, "Орлого тэнцүү":np.isclose(fact.revenue.sum(),m.revenue.sum())})
display(t12)

f = fact.copy()
for key,(dim,_) in dimensions.items():
    f = f.merge(dim,on=key,validate="many_to_one")
roll = f.groupby("quarter").revenue.sum()
drill = f.groupby(["quarter","month"]).revenue.sum()
slice_ = f.loc[f.city.eq("Эрдэнэт")].groupby("month").revenue.sum()
dice = f.loc[f.city.isin(["Дархан","Эрдэнэт"]) & f.department.eq("Хүнс")].pivot_table(index="category",columns="city",values="revenue",aggfunc="sum",fill_value=0)
pivot = f.pivot_table(index="store",columns="month",values="revenue",aggfunc="sum")/1000
for table in (roll,drill,slice_,dice,pivot):
    display(table.round(2))

basket = f.groupby(["store","receipt_id"]).revenue.sum()
store_basket = basket.groupby("store")
t14 = pd.Series({"Шууд дундаж":basket.mean(),"Sum/count":store_basket.sum().sum()/store_basket.count().sum(),"Дунджийн дундаж":store_basket.mean().mean(),"Шууд медиан":basket.median(),"Медианы медиан":store_basket.median().median()})
display(t14.round(2))

hier = {"time":["month","quarter"],"store":["store","city","region"],"item":["item","category","department"],"customer":["occupation"]}
def subsets(columns):
    for size in range(len(columns)+1):
        yield from combinations(columns,size)
def cube(frame, dims):
    return {keys:frame.groupby(list(keys)).revenue.agg(["sum","count"]).reset_index() if keys else pd.DataFrame({"sum":[frame.revenue.sum()],"count":[len(frame)]}) for keys in subsets(dims)}
t15 = pd.DataFrame({"L":{k:len(v) for k,v in hier.items()}})
t15["L+1"] = t15.L + 1
base = ["month","store","category"]
cube15 = pd.Series({", ".join(k) or "ALL":len(v) for k,v in cube(f,base).items()})
display(t15)
display(cube15)
print("Cuboid:",t15["L+1"].prod(),"Cell:",cube15.sum(),"Өдрийн base өсөлт:",len(cube(f,["date","store","item"])[("date","store","item")])/cube15.iloc[-1])

cu2 = cm.join(customers.set_index("customer_id").home_store).join(stores_src.set_index("store_id")[["store","city","region"]].rename(columns={"city":"home_city"}),on="home_store").rename(columns={"spend":"unused","total_spend":"spend"})
cu2["age_10"] = cu2.age//10*10
cu2["income_k"] = cu2.income//500*500
cu2["age_g"] = pd.cut(cu2.age,age_edges,labels=age_labels)
cu2["income_g"] = pd.cut(cu2.income,income_edges,labels=income_labels)
cu2["spend_g"] = pd.qcut(cu2.spend,3,labels=["Бага","Дунд","Өндөр"])
cu2["occ_g"] = cu2.occupation.replace({name:"Ажилтай" for name in cu2.occupation.unique() if name not in {"Оюутан","Бусад","Тэтгэвэр","Тэтгэвэрт"}}).replace({"Тэтгэвэр":"Бусад","Тэтгэвэрт":"Бусад"})
levels = {"age":["age","age_10","age_g"],"income":["income","income_k","income_g"],"spend":["spend","spend_g"],"occupation":["occupation","occ_g"],"store":["store","home_city","region"]}
def aoi(df, levels, threshold):
    positions = dict.fromkeys(levels,0)
    log = []
    while True:
        counts = {key:df[columns[positions[key]]].nunique() for key,columns in levels.items() if positions[key]+1<len(columns)}
        eligible = {key:count for key,count in counts.items() if count>threshold}
        if not eligible:
            break
        key = max(eligible,key=eligible.get)
        positions[key] += 1
        log.append((key,levels[key][positions[key]],eligible[key]))
    cols = [levels[key][pos] for key,pos in positions.items()]
    gen = df.groupby(cols,observed=True,dropna=False).size().rename("count").reset_index().sort_values("count",ascending=False)
    return gen.assign(pct=100*gen["count"]/len(df)),log
gen_rel, aoi_log = aoi(cu2,levels,4)
t16 = pd.DataFrame(aoi_log,columns=["Хэмжээс","Түвшин","Өмнөх тоо"])
display(t16)
display(gen_rel.head(6))
print("Эхний, эцсийн, босго 2:",len(cu2),len(gen_rel),len(aoi(cu2,levels,2)[0]))

t17 = gen_rel.groupby("occ_g")[["count","pct"]].sum()
student_rule = gen_rel.loc[gen_rel.occ_g.eq("Оюутан")].head(1)
display(t17)
display(student_rule)

dims = ["month","store","item"]
base_cube = cube(f,dims)[tuple(dims)]
def buc(rows,dims,k,cell,min_count,out):
    count = sum(row["count"] for row in rows)
    if count < min_count:
        return
    out.append({**dict.fromkeys(dims,"ALL"),**cell,"sum":sum(row["sum"] for row in rows),"count":count})
    for i in range(k,len(dims)):
        groups = {}
        for row in rows:
            groups.setdefault(row[dims[i]],[]).append(row)
        for value,group in groups.items():
            buc(group,dims,i+1,{**cell,dims[i]:value},min_count,out)
full_df = pd.concat(cube(f,dims).values(),ignore_index=True).fillna("ALL")
out = []
MIN_COUNT = 60
buc(base_cube.to_dict("records"),dims,0,{},MIN_COUNT,out)
ice_df = pd.DataFrame(out)
expected_ice = full_df.loc[full_df["count"].ge(MIN_COUNT),dims+["sum","count"]]
pd.testing.assert_frame_equal(ice_df.sort_values(dims).reset_index(drop=True),expected_ice.sort_values(dims).reset_index(drop=True),check_dtype=False)
t18 = pd.Series({"Бүтэн":len(full_df),"Iceberg":len(ice_df),"Хассан хувь":100*(1-len(ice_df)/len(full_df)),"Шалгалт":True})
display(t18)

dims_c = ["date","store","item"]
daily_cube = cube(f,dims_c)
closed_rows = []
for keys,parent in daily_cube.items():
    closed = pd.Series(True,index=parent.index)
    for new in set(dims_c)-set(keys):
        child = daily_cube[tuple(k for k in dims_c if k in (*keys,new))]
        child_max = parent.join(child.groupby(list(keys))["count"].max().rename("child"),on=list(keys)).child if keys else child["count"].max()
        closed &= parent["count"].ne(child_max)
    closed_rows.append((", ".join(keys) or "ALL",len(parent),closed.sum()))
t19 = pd.DataFrame(closed_rows,columns=["cuboid","cell","closed"])
display(t19)
print("Шахалт:",1-t19.closed.sum()/t19.cell.sum())

def exceptions(f,z_cut=3.5,period="month"):
    keys = ["store",period]
    totals = f.groupby(keys).receipt_id.nunique().rename("n_rec")
    p = f.groupby("item").receipt_id.nunique()/f.receipt_id.nunique()
    actual = f.groupby(["item",*keys]).receipt_id.nunique().rename("actual")
    result = p.rename("p").reset_index().merge(totals.reset_index(),how="cross").join(actual,on=["item",*keys])
    result["actual"] = result.actual.fillna(0).astype(int)
    result["expected"] = result.n_rec * result.p
    result["z"] = (result.actual-result.expected)/np.sqrt(result.expected*(1-result.p))
    return result.loc[result.z.abs().ge(z_cut),["item",*keys,"actual","expected","z"]].sort_values("z",key=lambda x:x.abs(),ascending=False)
t20 = exceptions(f)
holiday_ex = exceptions(f,period="is_tsagaan_sar")
display(t20.round(2))
display(holiday_ex.head().round(2))

def drill_exception(item,store):
    totals = f.loc[f.store.eq(store)].groupby("month").receipt_id.nunique()
    result = f.loc[f.item.eq(item)&f.store.eq(store)].groupby("month").agg(qty=("qty","sum"),price=("unit_price","mean"),revenue=("revenue","sum"),receipts=("receipt_id","nunique")).reindex(totals.index)
    result[["qty","revenue","receipts"]] = result[["qty","revenue","receipts"]].fillna(0)
    return result.assign(store_receipts=totals)
beer_detail = drill_exception("Пиво",stores_src.set_index("store_id").loc["S05","store"])
meat_detail = drill_exception("Мах",stores_src.set_index("store_id").loc["S04","store"])
display(beer_detail.round(2))
display(meat_detail.round(2))

bk = m.groupby("receipt_id").agg(items=("item",frozenset),date=("date","first"),customer_id=("customer_id","first"),store=("store","first"),occupation=("occupation","first"))
T_all = bk["items"].tolist()
n_all = len(T_all)
freq1 = pd.Series(Counter(item for transaction in T_all for item in transaction)).sort_values(ascending=False)/n_all
t22 = pd.Series({"Баримт":n_all,"Дундаж бараа":bk["items"].map(len).mean(),"Хамгийн урт":bk["items"].map(len).max()})
display(t22.round(3))
display(freq1.head().round(4))

def min_count_of(min_sup,n):
    return math.ceil(min_sup*n-1e-9)
def apriori(T,min_count):
    singletons = Counter(frozenset([item]) for transaction in T for item in transaction)
    level = {key:n for key,n in singletons.items() if n>=min_count}
    found = level.copy()
    log = [(1,len(singletons),len(level),0)]
    k = 2
    while level:
        joined = {a|b for a,b in combinations(level,2) if len(a|b)==k}
        if not joined:
            break
        candidates = {x for x in joined if all(frozenset(y) in level for y in combinations(x,k-1))}
        counts = Counter(frozenset(x) for transaction in T for x in combinations(transaction,k) if frozenset(x) in candidates)
        level = {key:n for key,n in counts.items() if n>=min_count}
        log.append((k,len(candidates),len(level),len(joined)-len(candidates)))
        found.update(level)
        k += 1
    return found,log
MIN_SUP = .03
started = time.perf_counter()
F,apr_log = apriori(T_all,min_count_of(MIN_SUP,n_all))
t_apr = time.perf_counter()-started
t23 = pd.DataFrame(apr_log,columns=["k","candidate","frequent","pruned"])
display(t23)
print("Бүх гурвал:",math.comb(len(freq1),3))

def gen_rules(F,n,min_conf):
    rows = []
    for x,count in F.items():
        for size in range(1,len(x)):
            for items in combinations(sorted(x),size):
                a = frozenset(items)
                b = x-a
                conf = count/F[a]
                if conf>=min_conf:
                    rows.append((", ".join(sorted(a)),", ".join(sorted(b)),count/n,conf,conf/(F[b]/n)))
    return pd.DataFrame(rows,columns=["lhs","rhs","support","confidence","lift"]).sort_values(["lift","lhs","rhs"],ascending=[False,True,True])
rules = gen_rules(F,n_all,.30)
strong_pos = rules.lift.gt(1.2).sum()
n_noise = rules.lift.between(.9,1.1).sum()
t24 = rules.head(8)
water_rule = rules.loc[rules.lhs.eq("Ус")&rules.rhs.eq("Талх")]
display(t24.round(4))
display(water_rule.round(4))
print("Дүрэм, хүчтэй, хамааралгүй:",len(rules),strong_pos,n_noise)

is_ts = bk.date.between("2026-02-06","2026-02-17")
T_ts,T_rest = bk.loc[is_ts,"items"].tolist(),bk.loc[~is_ts,"items"].tolist()
def sup_of(X,T):
    return sum(set(X)<=transaction for transaction in T)/len(T) if len(T) else 0
patterns = ["Мах","Гурил","Өндөг","Мах + Төмс","Гурил + Өндөг","Пиво","Пиво + Чипс"]
t25 = pd.DataFrame([(name,sup_of(name.split(" + "),T_ts),sup_of(name.split(" + "),T_rest)) for name in patterns],columns=["Багц","Цагаан сар","Бусад"])
t25["Харьцаа"] = t25["Цагаан сар"]/t25["Бусад"]
student = bk.occupation.eq("Оюутан").fillna(False)
segments = {"Оюутан":bk.loc[student,"items"],"Бусад":bk.loc[bk.occupation.notna()&~student,"items"]}
segment_table = pd.DataFrame([(name,len(tx),sup_of(["Пиво"],tx),sup_of(["Пиво","Чипс"],tx)/sup_of(["Пиво"],tx)) for name,tx in segments.items()],columns=["Бүлэг","Баримт","Support","Confidence"])
display(t25.round(4))
display(segment_table.round(4))

def eclat(T,min_count):
    tids = {}
    for i,transaction in enumerate(T):
        for item in transaction:
            tids.setdefault(item,set()).add(i)
    found = {}
    def visit(prefix, candidates):
        for index,(item,ids) in enumerate(candidates):
            pattern = prefix|{item}
            found[pattern] = len(ids)
            extensions = []
            for nxt,other in candidates[index+1:]:
                joint = ids&other
                if len(joint)>=min_count:
                    extensions.append((nxt,joint))
            visit(pattern,extensions)
    visit(frozenset(),[(item,ids) for item,ids in sorted(tids.items()) if len(ids)>=min_count])
    return found
started = time.perf_counter()
F_e = eclat(T_all,min_count_of(MIN_SUP,n_all))
t_e = time.perf_counter()-started
assert F_e == F
closed = {x for x in F if not any(x<y and F[x]==F[y] for y in F)}
maximal = {x for x in F if not any(x<y for y in F)}
t26 = pd.Series({"Apriori":len(F),"Eclat":len(F_e),"Ижил":True,"Closed":len(closed),"Maximal":len(maximal),"Apriori секунд":t_apr,"Eclat секунд":t_e})
display(t26)

cat_of = items_src.set_index("item").category.to_dict()
T_cat = [frozenset(cat_of[item] for item in transaction) for transaction in T_all]
F_cat,_ = apriori(T_cat,min_count_of(.05,n_all))
rules_cat = gen_rules(F_cat,n_all,.40)
def rule_metrics(T,a,b):
    support = sup_of([a,b],T)
    confidence = support/sup_of([a],T)
    return support,confidence,confidence/sup_of([b],T)
t27 = pd.DataFrame([rule_metrics(T_all,"Мах","Төмс"),rule_metrics(T_cat,cat_of["Мах"],"Хүнсний ногоо")],index=["Мах → Төмс","Мах → Хүнсний ногоо"],columns=["support","confidence","lift"])
display(t27.round(4))

audit = pd.Series({"Түүхий мөр":n0,"Давхардал хассан":n_duplicates,"Алдаатай мөр хассан":invalid_rows.any(axis=1).sum(),"Цэвэр fact":len(fact),"Баримт":n_all,"Харилцагч":len(customers),"Танигдсан мөрийн хувь":100*m.customer_id.notna().mean()})
display(audit)
