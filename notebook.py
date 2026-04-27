import pandas as pd
import numpy as np

np.random.seed(42)

n_clienti = 2000

clienti = pd.DataFrame({
    "cliente_id": range(1, n_clienti+1),
    "eta": np.random.normal(40, 12, n_clienti).astype(int),
    "sesso": np.random.choice(["M", "F"], n_clienti),
    "citta": np.random.choice(["Milano", "Roma", "Napoli", "Torino", "Bologna"], n_clienti),
    "canale_acquisizione": np.random.choice(["Instagram", "Google", "Referral", "TikTok"], n_clienti),
})
# Missing values
clienti.loc[np.random.choice(clienti.index, 100), "eta"] = np.nan

# Sporcare città
clienti.loc[np.random.choice(clienti.index, 50), "citta"] = " milano "
clienti.loc[np.random.choice(clienti.index, 50), "citta"] = "ROMA"
n_ordini = 10000

ordini = pd.DataFrame({
    "ordine_id": range(1, n_ordini+1),
    "cliente_id": np.random.randint(1, n_clienti+1, n_ordini),
    "valore_ordine": np.random.lognormal(mean=3.5, sigma=1, size=n_ordini),
    "costo_marketing": np.random.normal(10, 5, n_ordini),
})
# Outlier enormi
ordini.loc[np.random.choice(ordini.index, 10), "valore_ordine"] *= 50

# Costi marketing negativi
ordini.loc[ordini["costo_marketing"] < 0, "costo_marketing"] = np.nan
attivita = pd.DataFrame({
    "cliente_id": np.random.randint(1, n_clienti+1, 5000),
    "sessioni": np.random.poisson(5, 5000),
    "tempo_sul_sito": np.random.normal(8, 3, 5000),
})
# prima di mergiare le tabelle, procedo con un'aggregazione per evitare che il cliente_id si duplichi
ordini_agg=ordini.groupby("cliente_id").agg({
    "valore_ordine" : "sum",
    "ordine_id" : "count",
    "costo_marketing" : "sum"}).reset_index()
ordini_agg.rename(columns={"valore_ordine":"totale_spesa","ordine_id" : "numero_ordini", "costo_marketing" : "totale_marketing"}, inplace=True)
attivita_agg= attivita.groupby("cliente_id").agg({"sessioni" : "sum", "tempo_sul_sito" : "mean"})
attivita_agg.reset_index()
clienti_transazioni_attivita=clienti.merge(ordini_agg, on="cliente_id", how="left")\
                          .merge(attivita_agg, on="cliente_id", how="left")
clienti_transazioni_attivita.head()
# controllo se ogni elemento ha il giusto tipo
clienti_transazioni_attivita.info()
# aggiustiamo i nomi delle citta in modo che siano unici
clienti_transazioni_attivita["citta"]=clienti_transazioni_attivita["citta"].str.strip().str.lower().str.title()
clienti_transazioni_attivita["citta"].unique()
# eliminiamo i nan che sono inferiori al 5% del dataframe
cols_with_nan= clienti_transazioni_attivita.isna().sum()
threshold= len(clienti_transazioni_attivita) * 0.05
cols_to_drop= clienti_transazioni_attivita.columns[clienti_transazioni_attivita.isna().sum() >= threshold]
print(cols_to_drop)
clienti_transazioni_attivita.dropna(subset=cols_to_drop, inplace=True)
# imputiamo per gruppo l'eta
clienti_dict= clienti_transazioni_attivita.groupby("citta")["eta"].median().to_dict()
clienti_transazioni_attivita["eta"]= clienti_transazioni_attivita["eta"].fillna(clienti_transazioni_attivita["citta"].map(clienti_dict))
 #imputiamo con una statistica le altre 2 colonne
clienti_transazioni_attivita["sessioni"]= clienti_transazioni_attivita["sessioni"].fillna(clienti_transazioni_attivita["sessioni"].median())
clienti_transazioni_attivita["tempo_sul_sito"]= clienti_transazioni_attivita["tempo_sul_sito"].fillna(clienti_transazioni_attivita["tempo_sul_sito"].mean())
# gestisco i valori negativi nella colonna costo market, trasformandoli in nan e imputando una statistica
clienti_transazioni_attivita.loc[clienti_transazioni_attivita["totale_marketing"] < 0, "totale_marketing"] = np.nan
# cerchiamo gli outliers fra le colonne
numeric_cols= clienti_transazioni_attivita.select_dtypes(include=np.number).columns
for col in numeric_cols:
    q75= clienti_transazioni_attivita[col].quantile(0.75)
    q25= clienti_transazioni_attivita[col].quantile(0.25)
    iqr= q75 - q25
    upper= q75 + (1.5 * iqr)
    lower= q25 - (1.5 * iqr)
    outliers=clienti_transazioni_attivita[(clienti_transazioni_attivita[col] < lower) | (clienti_transazioni_attivita[col] > upper)]
    print(f"Colonna: {col}")
    print(f"Numero outlier: {len(outliers)}")
    print("-" * 30)
# gli outlier non sono sempre da eliminare.
# calcoliamo profitto, aov, frequenza media di ordine per sessione
clienti_transazioni_attivita["profitto"]= clienti_transazioni_attivita["totale_spesa"] - clienti_transazioni_attivita["totale_marketing"]
clienti_transazioni_attivita["AOV"]= clienti_transazioni_attivita["totale_spesa"] / clienti_transazioni_attivita["numero_ordini"]
clienti_transazioni_attivita["frequenza_media"]= clienti_transazioni_attivita["numero_ordini"] / clienti_transazioni_attivita["sessioni"]
print(clienti_transazioni_attivita[["profitto", "AOV", "frequenza_media", "sessioni"]])
# calcoliamo profitto medio per canale
clienti_transazioni_attivita["mean prof per canal"]= (clienti_transazioni_attivita.groupby("canale_acquisizione")["profitto"].transform("mean"))
clienti_transazioni_attivita[["canale_acquisizione","profitto","mean prof per canal"]].head()
# guardiamo la correlazione fra le variabili
sns.heatmap(clienti_transazioni_attivita.corr(numeric_only=True), annot=True)
# proviamo a fare simple sampling
cta_sample= clienti_transazioni_attivita.sample(n=300, random_state=2026)
cta_sample["profitto"].mean()
np.float64(209.72974685948788)
clienti_transazioni_attivita["profitto"].mean()
np.float64(238.9626729074656)
# systematic adesso
sample_size=5
pop_size= len(clienti_transazioni_attivita)
interval= pop_size // sample_size
systematic_sample=clienti_transazioni_attivita.iloc[::interval]
# adesso a strati
sample_strat = (
    clienti_transazioni_attivita.groupby("canale_acquisizione")
      .sample(frac=0.2, random_state=42)
)
clienti_transazioni_attivita["canale_acquisizione"].value_counts(normalize=True)
sample_strat["canale_acquisizione"].value_counts(normalize=True)
# visualizziamo
sns.histplot(data=clienti_transazioni_attivita, x="profitto")
sns.catplot(x="canale_acquisizione", y="profitto", data=clienti_transazioni_attivita, kind="box", showfliers=False, whis=[0,100])
sns.relplot(x="totale_spesa", y="sessioni", data=clienti_transazioni_attivita, kind="scatter")
