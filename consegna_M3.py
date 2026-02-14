#CONSIDERAZIONI
#Trovandomi al termine del percoso di studi universitari in informatica per la produzione del software
#Trovandomi in scrittura di tesi con presentazione progettuale in Python + Next.js e React per i metodi numerici
#COME studente VOGLIO poter usare vs code PER adeguare al meglio la consegna del modulo con i miei percorsi di apprendimento gia attivi

#Analisi diffusione covid-19 - CONSEGNA MODULO 3
import pandas as pd #per gestione dei dati tabellari
import matplotlib.pyplot as plt #per grafici base
import seaborn as sns #per grafici statistici

#CARICAMENTO DATI
url = "https://raw.githubusercontent.com/owid/covid-19-data/master/public/data/owid-covid-data.csv"

#carico unicamente le colonne minime per svolgere la traccia
usecols=[
    "continent", "location", "date",
    "total_cases", "new_cases",
    "icu_patients", "hosp_patients"
]

df=pd.read_csv(url, usecols=usecols) #leggo csv remoto usando solo le colonne che mi interessano
df["date"]=pd.to_datetime(df["date"]) #convesrione date

print (df.head()) #return le prime righe del dataset per un rapido check

#DIMENSIONI DATASET E METADATI
print("\n -DIMENSIONI-")
print ("modello (righe, colonne):", df.shape) #ret num righe e colonne

print("\n -COLONNE-")
print(df.columns) #ret nomi colonne

print("\n -TIPI DI DATI-")
print(df.dtypes) #ret tipo di dato per ogni colonna

print("\n -INFO-")
df.info()#ret info dettagliate, not null, type, memory

print("\n -DESCRIZIONE-")
print(df.describe())#ret statistiche descrittive per colonne numeric

print("\n -RIGHE CON CONTINENT NaN-")
print("\n -NUM RIGHE CON CONTINENT NaN-:", df["continent"].isna().sum()) #ret quante righe hanno continent mancante
print(df[df["continent"].isna()][["location", "date"]].head(10)) #ret alcune righe con continent Nan, mi serve per capire quali location sono aggregate

#MANIPOLAZIONI ∀continente
continents=["Africa", "Asia", "Europe", "North America", "South America", "Oceania"]
df_c = df[df["location"].isin(continents + ["World"])].copy() #prendo solo le righe aggregate e filtro il dataset
latest = ( df_c.sort_values(["location", "date"]) .dropna(subset=["total_cases"]) .groupby("location", as_index=False) .tail(1) ) #ordino per location e data, prendo l'ultima riga con total_cases non nullo per ogni location
world_total = float(latest.loc[latest["location"] == "World", "total_cases"].iloc[0])#estraggo il totale dei casi del mondo come riferimento per le percentuali
continent_summary = latest[latest["location"].isin(continents)].copy() #seleziono solo le righe dei continenti dal dataframe LATEST
continent_summary["pct_world"] = continent_summary["total_cases"] / world_total * 100 #clcolo la percentuale dei casi ∀ continente sul tot mondiale
continent_summary = continent_summary[["location", "date", "total_cases", "pct_world"]]#mantengo solo le colonne che mi servono
continent_summary = continent_summary.sort_values("total_cases", ascending=False)#ordino per numero di casi totali

print("\n -CONTINENTI: casi + percentuali sul mondo")
print (continent_summary)#tampo tab riassuntiva

#MANIPOLAZIONI ITALIA 2022
italy_2022 = df[(df["location"] == "Italy") & (df["date"].dt.year == 2022)].copy() #filtro dataset
italy_2022_misura = italy_2022[italy_2022["new_cases"] !=0].copy() #filtro giorni rimuovendo quelli new_cases NaN

print ("\n -ITALIA 2022-")
print("Righe Italia 2022:", italy_2022.shape[0]) #ret num totale di righe

print("Righe dopo filtro misurazioni: ", italy_2022_misura.shape[0])
print(italy_2022_misura.head())#ret prime righe del dataset filtrato

#caso total_case
ax = italy_2022_misura.plot(x="date", y="total_cases", kind="line", title="Italy 2022 - Total cases", legend=False)#creo grafico lineare di andamento  dei casi
ax.set_xlabel("Date") #etichetta ascissa
ax.set_ylabel("Total cases") #etichetta ordinata
plt.show() #stampa grafico
#caso new_cases
ax = italy_2022_misura.plot(x="date", y="new_cases", kind="line", title="Italy 2022 - New cases", legend=False) #creo grafico lineare dei nuovi casi giornalieri
ax.set_xlabel("Date") #etichetta ascissa 
ax.set_ylabel("New cases") # etichetta ordinata 
plt.show() #stampa grafico

#ICU ITALIA, GERMANIA, FRANCIA PERIODO MAGGIO 2022
countries_icu = ["Italy", "Germany", "France"] 
start_date = pd.to_datetime("2022-05-01")
end_date = pd.to_datetime("2023-04-30")
icu_df = df[ (df["location"].isin(countries_icu)) & (df["date"] >= start_date) & (df["date"] <= end_date) ].copy() #filtrO il dataset per i tre Paesi e per l’intervallo di date richiesto
icu_df = icu_df.dropna(subset=["icu_patients"]) #rimuovo le righe senza dato sui pazienti in terapia intensiva

print("\n-ICU STATS periodo maggio")
print(icu_df.groupby("location")["icu_patients"].describe()[["count", "mean", "50%", "min", "max"]]) #calcola e ret statistiche descrittive (conteggio, media, mediana, min, max) per ICU per paese
plt.figure() #nuova figura per grafico

sns.boxplot(data=icu_df, x="location", y="icu_patients") #boxplot dei pazienti ICU per ciascun paese

plt.title("ICU patients (May 2022 - Apr 2023)") #titolo del grafico
plt.xlabel("Country") # etichetta ascissa
plt.ylabel("ICU patients") # etichetta ordinata
plt.show() #mostra il boxplot

#dal boxplot si nota che Germania e Francia hanno valori di ICU nettamente piu alti e comparabili
#l'italia ha una mediana molto piu bassa e una dispersione piu contenuta
#QUINDI nel periodo considerato la pressione ICU risulta decisamente inferiore rispetto ai due paesi di confronto

#HOSP PATIENTS- Italia, Germania, Francia, Spagna nel 2021
countries_hosp = ["Italy", "Germany", "France", "Spain"]
hosp_2021 = df[(df["location"].isin(countries_hosp)) & (df["date"].dt.year == 2021)].copy()#filtra il dataset per i quattro Paesi e per l’anno 2021 

hosp_sum = hosp_2021.groupby("location")["hosp_patients"].sum(min_count=1) #calcolo la somma dei pazienti ospedalizzati per paese not null
hosp_nulls = hosp_2021.groupby("location")["hosp_patients"].apply(lambda s: s.isna().sum()) #conto i null
hosp_rows = hosp_2021.groupby("location")["hosp_patients"].size() #conto il numero totale di righe per ogni paese
hosp_report = pd.DataFrame({ "rows_2021": hosp_rows, "null_hosp_patients": hosp_nulls, "sum_hosp_patients": hosp_sum }) #costruisco un dataframe riassuntivo con righe totali, nulli e somma ospedalizzati
hosp_report["pct_null"] = hosp_report["null_hosp_patients"] / hosp_report["rows_2021"] * 100 #calcolo la percentuale di valori mancanti per ogni Paese

print("\n-HOSP REPORT 2021-")
print(hosp_report.sort_values("sum_hosp_patients", ascending=False))#ret il report ordinato per somma di ospedalizzati

ax = hosp_sum.dropna().sort_values(ascending=False).plot(kind="bar", title="Sum hosp_patients (2021)") #creo un grafico a barre con la somma dei pazienti ospedalizzatii
ax.set_xlabel("Country") # etichetta ascisse
ax.set_ylabel("Sum hosp_patients") # etichetta ordinata 
plt.show() #ret il grafico a barre 

#Francia, Italia e Spagna non presentano valorii nulli in hosp_patients, quindi la somma è affidabile
#la Germania invece ha il 100% di valori nulli, in questo caso una sostituizione (es. con 0 o con media) falserebbe l'analisi
#QUINDI il dato va lasciato mancante ed eventualmente la Germania esclusa da quel confronto
