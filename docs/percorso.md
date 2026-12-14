[🇬🇧 English](journey.md) · [🇮🇹 Italiano](percorso.md)

# Il percorso, in breve

Questa parte racconta come sono arrivato al modello consegnato: le fasi, cosa ho visto in ognuna, cosa ho imparato e le scelte pratiche che ho fatto per stare nei tempi. I numeri sono il CER sul validation, salvo dove scrivo "test" (quello della webapp).

Il risultato finale, in tre consegne sulla webapp:

| Consegna | Modello | CER test | Exact |
|---|---|---|---|
| 1 | C033 (fine ricerca di struttura) | 7,9% | 83,1% |
| 2 | P030, 30 epoche | 6,6% | 84,5% |
| 3 | F02 = P030, 200 epoche su train + validation | **6,0%** | **86,6%** |

Partivo dalla baseline del notebook, che dopo 6 epoche era al 37% di CER.

## 1. Capire il codice prima di toccarlo

Prima di cambiare qualcosa ho letto la cella di training riga per riga. Le cose che mi sono rimaste:

- **Teacher forcing**: in training il decoder riceve sempre i caratteri veri precedenti (`prefix = sequence[:, :-1]`, `target = sequence[:, 1:]`). La **maschera causale** gli impedisce di guardare avanti, altrimenti copierebbe il carattere dopo.
- **La loss si somma e poi si divide per i caratteri veri**, non si fa la media delle medie dei batch: un batch con pochi caratteri altrimenti pesa troppo.
- **AdamW contro Adam**: l'aggiornamento è lo stesso, cambia solo il weight decay. In AdamW è separato e uguale per tutti i pesi; il decay per passo è `lr·wd`, quindi se cambio il learning rate cambia anche la regolarizzazione.
- **Weight decay** come tiro alla fune: il gradiente tiene grandi i pesi utili, il decay spinge verso zero quelli inutili.

Da qui la regola che ho seguito sempre: **una modifica alla volta, più seed, e parlo di "effetto reale" solo se la differenza è almeno il doppio della sua variabilità** (rapporto > 2).

## 2. Una base solida (fase B)

La prima base (B00) usava una CNN su tutta l'immagine invece delle 19 patch tagliate a mano, AdamW, warmup + coseno e 15 epoche: CER 11,3%, già lontanissimo dal 37% di partenza.

Su questa base ho provato le modifiche una per volta, con 3-5 seed:

- **Weight decay 0,1** invece di 0,01: −0,5 punti su 5 seed su 5. Il primo effetto reale.
- **LR 0,004** sopra al WD 0,1: altro −0,5 (10,5%). Salendo a 0,006 e 0,008 peggiorava, quindi mi sono fermato.
- Label smoothing, dropout nella CNN, positional encoding imparabile: **nessun guadagno**.

## 3. Una scorciatoia che non ho consegnato (pipeline F)

In parallelo avevo una pipeline più "ricca" (F) con EMA dei pesi, una loss CTC ausiliaria, label smoothing e augmentation forte. A 90 epoche arrivava al **3,5%**, molto meglio di tutto il resto in quel momento.

Confrontandola a pari epoche con le mie run (a 10, 20 e 30 epoche era sempre avanti) ho capito che **il vantaggio veniva dalla regolarizzazione, non dalle epoche**. Non l'ho consegnata perché non conoscevo abbastanza bene EMA e CTC ausiliaria da spiegarle. Però mi ha indicato dove guardare dopo.

## 4. Ricerca della struttura con Optuna (ricerca C)

Qui ho lasciato a Optuna (TPE) la scelta di struttura e iperparametri insieme: dimensione del modello, layer di encoder e decoder, attivazione, CNN, LR, WD, warmup. Sempre 30 epoche, sempre dentro i limiti dell'export (≤ 2000 nodi, ≤ 20 MiB).

Alcune idee che ho aggiunto lungo la strada:

- **Fughe**: dopo 12 proposte senza un record, Optuna va a esplorare per un po' una zona lontana, invece di continuare a rifinire la stessa.
- **Zona esclusa**: con **warmup 0 il training collassava 11 volte su 11**. Ho escluso solo le zone che collassavano quasi sempre, non quelle solo "brutte".
- **Vincolo "decoder più profondo dell'encoder"**: si attivava da solo se le 5 migliori lo rispettavano tutte. È successo.
- **Soglia minima di nodi** (≥ 1600): per cercare vicino ai limiti, dove c'è più capacità.
- **Layer ripetuti**: lo stesso layer richiamato due volte (pesi condivisi). Rispetto a due layer distinti il CER era uguale (5,09 contro 5,22%, rumore) ma risparmiava circa 3 MiB.

Correlazioni interessanti uscite dall'analisi delle prove:

- **Il learning rate da solo spiega circa il 74% della variabilità del CER.**
- Il **CER all'epoca 10 è già molto correlato con quello finale** (rho 0,72): per questo ho potuto fermare presto le prove brutte (pruning).
- **GELU** è stata la migliore: 5,6% di media contro 9,3% dell'attivazione mista e 10,6% di ReLU.
- **Una correlazione falsa**: MiB e CER sembravano legati (rho −0,71), ma dentro ogni periodo della ricerca la correlazione spariva. Era solo che le prove più tarde erano sia più grandi sia meglio regolate. È il classico confondente, visto dal vivo.
- Le 10 migliori stavano tutte entro 0,3 punti: **sotto quella soglia è rumore di seed**, non struttura migliore.

La migliore era C070 (4,8%). La prima consegna è stata C033 (5,1% sul validation, **7,9% sul test**).

## 5. L'attivazione mista e un bug trovato per caso

Avevo provato un'attivazione "mista": nel feed-forward di ogni layer una combinazione appresa di 7 attivazioni (softmax sui pesi). Leggendo i pesi dai checkpoint, **l'encoder sceglieva da solo SiLU o GELU**, e la scelta era più netta nei layer profondi.

Nel decoder invece i pesi restavano uniformi, come se non imparasse niente. Era il sintomo di un **bug**: `nn.Transformer` crea i layer del decoder con una copia profonda (`deepcopy`), e con la versione di PyTorch che usavo la copia rimetteva l'attivazione a ReLU. **Il decoder aveva sempre usato ReLU**, qualunque attivazione scegliessi.

L'ho corretto passando l'attivazione come stringa e ho rifatto le migliori (run D): **CER uguale a prima** (differenze sotto 0,2 punti). Il bug non contava molto, ma senza i pesi della mista non me ne sarei mai accorto.

## 6. Dove mettere i MiB (prove E)

Avendo margine sui MiB, ho provato a spenderli in posti diversi:

- **nel decoder** (più layer distinti, o un feed-forward più grande): nessun miglioramento;
- **nella CNN** (canali 64-128-256 invece di 32-64-128): −0,2 punti, l'unica cosa che ha aiutato.

Conclusione: **i MiB servono nella CNN, cioè a "vedere" meglio, non nel decoder.** Questo ha guidato tutto quello che è venuto dopo.

## 7. Data augmentation (fase A)

L'augmentation l'ho scritta io nel notebook: zoom 0,90-1,00, rotazione fino a 2°, spessore del tratto leggero e raro, bordo sinistro fisso, niente specchio (una parola specchiata non è più una parola).

Poi Optuna ha cercato solo i parametri dell'augmentation su 3 strutture fisse, partendo dai miei valori, dalla metà e da una volta e mezza. Risultati:

- **la versione leggera (metà dei miei valori) era la migliore** in media;
- **aiutava soprattutto la CNN larga** (4,64 → 4,35%), poco le altre;
- **non riduceva il gap tra train e validation**: il train restava sotto lo 0,35% di CER.

Quindi l'augmentation da sola non risolveva l'overfitting. Ho fermato la fase A a 7 proposte su 20 per passare a capire il perché.

## 8. Il vero problema: il decoder impara il vocabolario

Guardando gli errori per tipo di parola è uscita la cosa più interessante di tutto il lavoro:

- le parole del validation **mai viste nel train** sono l'8,8% delle parole, ma fanno **il 37% degli errori** (CER 13% su di loro);
- il train ha solo 7.777 parole diverse, e **le 100 più frequenti coprono il 52%** del train;
- il decoder, **senza guardare l'immagine**, indovina il 33-37% dei caratteri: è diventato un piccolo modello di linguaggio;
- il dropout del transformer era a 0 in tutte le mie basi.

In pratica il modello non overfittava sulle immagini, ma sulle parole: le "ricordava" invece di leggerle.

## 9. Le leve contro la memorizzazione (fase B finale)

Per questo ho aggiunto sei leve, tutte accese insieme nella ricerca:

- **token dropout** (0,1-0,3): nasconde a caso caratteri del prefix, così il decoder deve guardare l'immagine;
- **label smoothing** (0,06-0,2);
- **dropout nel decoder** (0,15-0,5) e **nel transformer** (0,05-0,3);
- **parole sintetiche** (10-50% dei batch): immagini di parole inventate, che il decoder non può conoscere a memoria;
- **ribilanciamento** (0,05-0,3): pesca meno spesso le parole molto frequenti.

Ho cambiato anche l'obiettivo di Optuna: **media 50/50 tra il CER totale e il CER sulle parole mai viste**, perché il test della webapp è più simile alle seconde.

Cosa è venuto fuori:

- il **token dropout** da solo era la leva migliore sul CER (4,35 → 4,07%);
- il **label smoothing da solo peggiorava**; funzionava solo insieme alle altre;
- **tutte insieme** davano il miglior CER sulle parole mai viste (10,9 → 8,6%);
- **troppa regolarizzazione** peggiora (dropout decoder 0,5 + smoothing 0,2: 4,67%);
- **senza augmentation si perde circa un punto**, quindi qui l'augmentation contava davvero.

Unendo questo alla lezione delle prove E è nata la famiglia **LARGA**: CNN molto larga (96-192-384) e decoder piccolo (un solo layer ripetuto 4 volte, circa 4 MiB). La migliore, **P030, è arrivata al 3,76%, con il 7,6% sulle parole mai viste.** Le CNN a 4 livelli e i d_model sopra 256 andavano sempre peggio.

## 10. Verifiche prima di scegliere

Con un solo seed il rumore era circa ±0,35 punti, troppo per scegliere tra i primi. Ho rifatto le 6 migliori con il seed 43: **P030 è rimasta la migliore** (media 3,82%, parole mai viste 7,76%). Anche due varianti con ancora più MiB nella CNN non l'hanno battuta.

L'analisi degli errori di P030 diceva che:

- **la memorizzazione era quasi sparita**; restavano errori di lettura veri (a/o, m/n, r/n, apostrofo/virgola);
- **circa il 24% degli errori non si può correggere**: etichette sbagliate, maiuscole e punteggiatura ambigue. Senza quelli P030 starebbe intorno al 2,9%. Ho deciso di non fare correzioni ad hoc;
- due modelli diversi sbagliano parole diverse: prendendo sempre la risposta giusta tra P030 e un'altra struttura si arriverebbe al 2,6%.

![Parole sbagliate da tutti i modelli con la stessa predizione](../img/same_error_all_models.png)

## 11. Training finale ed export

A 30 epoche il LR coseno arriva a zero e il training si ferma lì; nella pipeline F passare da 30 a 90 epoche aveva dato −17%. Per questo ho fatto due run finali di P030 a **200 epoche**:

- **F01**, solo train, salvando la migliore sul validation: **3,25%** (3,43% dopo l'export ONNX). Era il controllo che la run lunga fosse sana;
- **F02**, su train + validation, salvando l'ultima epoca: è quella consegnata (**6,0% sul test, 86,6% exact**).

C'era anche una riserva a 90 epoche sul PC fisso, nel caso Colab si fermasse.

L'export ha avuto una sorpresa: il primo ONNX di P030 passava tutti i controlli in locale, ma la webapp lo rifiutava ("could not run this model"). La causa più probabile era il limite di memoria della GPU della webapp (512 MiB): la CNN larga a piena risoluzione, rifatta a ogni passo del decoding, ci stava stretta. **Spezzando la CNN in pezzi nell'export** il modello è passato. Rispetto al validation il test resta 2-3 punti più alto per tutti i modelli.

## 12. Come ho gestito tempo e macchine

Tutto questo è stato fatto in pochi giorni, con quattro GPU molto diverse:

- **PC fisso** (GTX 1050 Ti): gestiva la coda e le ricerche;
- **portatile** (Radeon 780M con ROCm): lento (510-880 s per epoca), ma utile come "esploratore" casuale di Optuna;
- **Colab** T4, poi L4 (circa 2,2 volte la T4) e A100.

Le scelte pratiche che hanno fatto risparmiare di più:

- **Una coda condivisa** su Drive (e via SSH dal portatile al fisso): ogni macchina prendeva la prova successiva, senza training distribuito.
- **Calibrazione tra GPU**: prima di far entrare una GPU nuova nella ricerca, rifacevo una run già nota e confrontavo (T4 +0,11 punti rispetto al fisso). I numeri di GPU diverse non li mescolavo senza questo controllo.
- **Pruning**: le prove chiaramente peggiori si fermavano all'epoca 20 (più del 15% sopra la mediana).
- **Unità Colab**: la A100 costava circa 9,6 unità all'ora. Ne ho tenute da parte circa 45 per le run finali e l'ho fatta spegnere da sola la mattina.
- **Più run in parallelo sulla A100 aiutano poco**: con 4 run insieme solo +7% di velocità, perché il limite era la CPU che prepara i batch, non la GPU.
- **Tagliare**: fase A da 20 a 7 proposte, seed 44 annullato, prove a 90 epoche saltate, stop alle prove di confronto la sera prima del training finale. La scadenza l'ho spostata una volta sola, da venerdì a domenica, per avere tempo per augmentation e training lungo.

Anche gli imprevisti hanno insegnato qualcosa: un riavvio per Windows Update mi ha fatto perdere una run a metà (da lì checkpoint e ripresa automatica), e un id ripetuto nella coda ha bloccato il fisso per 5 ore (da lì id unici controllati).

## 13. Cosa mi porto via

- La regolarizzazione conta più delle epoche e della dimensione del modello.
- Prima di regolarizzare a caso bisogna capire **che cosa** il modello sta memorizzando: qui non erano le immagini, erano le parole.
- La capacità va messa dove serve: nella CNN, non nel decoder.
- Una correlazione può nascere solo dal periodo in cui hai fatto le prove.
- Sotto il rumore di seed non si sceglie niente: servono più seed.
- I pesi interni di un modello (come quelli dell'attivazione mista) possono svelare un bug che le metriche non mostrano.
- Un modello valido in locale può non girare dove verrà valutato: va provato nelle stesse condizioni.
