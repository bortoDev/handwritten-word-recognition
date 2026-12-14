<p align="center">
  🇬🇧 <a href="README.md">English</a> · 🇮🇹 <b>Italiano</b>
</p>

# Riconoscimento di parole scritte a mano con CNN + Transformer

Un modello che legge una parola inglese scritta a mano da un'immagine in scala di grigi 32×160 (dataset IAM).
L'ho costruito come compito universitario per un corso di Machine Learning (2026). Il modello è stato valutato su un test set nascosto.

| | CER test | Exact match |
|---|---|---|
| Baseline di partenza (6 epoche) | ~37% (validation) | – |
| Fine della mia ricerca di architettura | 7,9% | 83,1% |
| **Modello finale** | **6,0%** | **86,6%** |

## I vincoli

La parte interessante del compito era lo spazio in cui il modello doveva stare. Il modello allenato andava esportato in
**un solo file ONNX** con:

- **al massimo 2000 nodi** nel grafo;
- **al massimo 20 MiB** di pesi;
- **niente cicli né condizioni** nel grafo (niente `If`, `Loop`, `Scan`), opset 13–18;
- input fisso `[B, 1, 32, 160]` e output `[B, 19, 81]` (fino a 19 caratteri, 81 simboli).

I due limiti tirano in direzioni diverse: i MiB limitano i *parametri*, i nodi limitano il *calcolo scritto nel grafo*.
Quasi tutte le scelte qui sotto nascono dal giocare questi due limiti uno contro l'altro.

## 1. Il loop sui layer del Transformer

Ho reso l'ordine dei layer del Transformer un parametro: per esempio `ORDINE_DECODER = [1, 1, 1, 1]` vuol dire
"usa il layer 1 del decoder quattro volte", con gli stessi pesi ogni volta. Qualsiasi ordine è ammesso (`[1, 2, 1, 2]`, `[1, 1, 2]`, ...),
e la ricerca di architettura poteva sceglierlo.

```python
for numero in ORDINE_DECODER:                      # es. [1, 1, 1, 1]
    hidden = self.transformer.decoder.layers[numero - 1](
        hidden, memory, tgt_mask=causal_mask, tgt_key_padding_mask=prefix.eq(PAD))
```

Cosa ho imparato:

- **Un layer ripetuto funzionava come due layer distinti** (5,09% contro 5,22% di CER, dentro il rumore di seed) e
  **risparmiava circa 3 MiB**.
- **Un layer ripetuto è gratis in MiB ma non in nodi.** Il grafo non ha cicli, quindi ogni uso di un layer viene
  riscritto nel grafo ONNX. Ogni passaggio nel decoder costa circa 388 nodi, ogni passaggio nell'encoder circa 163.
  Quindi con i pesi condivisi è il **limite sui nodi**, non quello sui MiB, a decidere quanto può essere profondo il modello.
- I nodi sono diventati la risorsa scarsa, quindi li ho risparmiati anche nell'export: trasformando ogni nodo `Constant`
  in un initializer del grafo il calcolo resta lo stesso, con **centinaia di nodi in meno**.
- Così si sono liberati MiB per il posto dove servivano (sezione 3). Il modello finale usa **un layer di encoder ripetuto 2 volte**
  e **un layer di decoder ripetuto 4 volte**: tutto il decoder costa solo circa 4 MiB.

## 2. Far scegliere alla rete la sua attivazione

Invece di scegliere io la funzione di attivazione, l'ho fatta imparare alla rete. Nel feed-forward di ogni layer del
Transformer ho messo un **mix appreso di 7 funzioni** (ReLU, GELU, SiLU, LeakyReLU, ELU, Mish, tanh):

```python
pesi = torch.softmax(self.logit, dim=0)          # un peso appreso per attivazione, somma 1
uscita = sum(p * f(x) for p, f in zip(pesi, self.funzioni))
```

I pesi partono uguali, quindi all'inizio ogni funzione conta allo stesso modo. Poi li ho letti dai checkpoint:

- nell'**encoder** la rete **ha scelto da sola SiLU o GELU**, e la scelta diventava **più netta nei layer profondi**;
- nella ricerca, poi, GELU è stata la scelta fissa migliore: 5,6% di CER medio, contro 9,3% del mix e 10,6% di ReLU.
  Il mix è servito come *sonda* per trovare l'attivazione giusta, non come attivazione finale;
- nel **decoder** i pesi restavano uniformi, come se non imparasse niente. Era il sintomo di un **bug**:
  `nn.Transformer` costruisce i layer del decoder con una deep copy, e con la mia versione di PyTorch la copia rimetteva
  l'attivazione a ReLU. **Il decoder aveva sempre usato ReLU**, qualunque cosa impostassi. Nessuna metrica lo mostrava;
  i pesi sì. Dopo la correzione il CER è cambiato poco (meno di 0,2 punti), ma da lì tutti i confronti erano corretti.

## 3. Una CNN più larga batte un decoder più grande

Con i MiB avanzati ho provato a spenderli in posti diversi, due seed per prova:

| Dove sono andati i MiB in più | CER medio |
|---|---|
| riferimento (2+2 layer, CNN 32-64-128) | ~5,0% |
| più layer distinti nel decoder (3+1) | 5,17% |
| feed-forward del decoder più grande (2048, poi 2688) | 5,12%, 5,08% |
| **CNN più larga (64-128-256)** | **4,81%** |

**I MiB nel decoder non davano niente; i MiB nella CNN, cioè nel "vedere" meglio, aiutavano.**
Seguendo questa idea il modello finale ha una CNN molto larga (**96-192-384** canali) e il piccolo decoder condiviso della
sezione 1. Ho provato anche CNN ancora più larghe e CNN a 4 livelli: non erano migliori.

## 4. Analisi degli errori: il modello ricordava le parole invece di leggerle

L'augmentation non chiudeva il gap tra train (CER < 0,35%) e validation. Allora ho guardato **quali** parole sbagliava:

- le parole del validation **mai viste nel train** erano l'8,8% delle parole, ma il **37% degli errori**;
- il train ha solo 7.777 parole diverse, e le 100 più frequenti ne coprono il 52%;
- **senza nessuna immagine**, il decoder indovinava comunque il 33-37% dei caratteri.

Il decoder era diventato un piccolo modello di linguaggio del vocabolario del train. Così ho aggiunto leve mirate a quel problema:

| Leva | Idea |
|---|---|
| Parole sintetiche | attacca due parole vere del batch ("of" + "them" → "ofthem"): scrittura vera, sequenza di lettere sconosciuta |
| Ribilanciamento | pesca meno spesso le parole molto frequenti |
| Token dropout | nasconde a caso caratteri del prefix del decoder, così deve guardare l'immagine |
| Dropout decoder / transformer, label smoothing | regolarizzazione classica, cercata insieme alle altre |

Ho anche cambiato l'obiettivo della ricerca: media tra CER totale e **CER sulle parole mai viste**, perché il test
nascosto si comporta più come queste. Sulla stessa struttura, tutte le leve insieme hanno portato il CER sulle parole mai
viste dal 10,9% all'8,6%; con la struttura finale più larga è arrivato al **7,6%**. Il modello finale tiene le parole
sintetiche (40% di ogni batch), il ribilanciamento e un po' di label smoothing; per quella struttura la ricerca ha messo
a 0 token dropout e dropout del transformer.

![Parole sintetiche](img/synthetic_words.png)

L'analisi degli errori della configurazione finale (run a 30 epoche) diceva che:

- **la memorizzazione era quasi sparita**; restano veri errori di lettura: a/o, m/n, r/n, apostrofo/virgola;
- **circa il 24% degli errori non si può correggere**: etichette sbagliate, maiuscole e punteggiatura ambigue. Senza
  quelli il CER sul validation sarebbe circa 2,9% invece di 3,8%;
- **modelli diversi sbagliano parole diverse**: prendendo sempre la risposta giusta tra due dei miei modelli migliori
  si arriverebbe al 2,6%, quindi c'è ancora margine nella varianza tra run.

![Parole sbagliate allo stesso modo da tutti i modelli](img/same_error_all_models.png)

## Altre cose che ho imparato

- **Una correlazione falsa, vista dal vivo.** Dimensione del modello e CER sembravano legati (rho −0,71), ma dentro
  ogni periodo della ricerca la correlazione spariva: le prove più tarde erano sia più grandi sia meglio regolate.
- **Prima il rumore di seed.** Con un solo seed il rumore era circa ±0,35 punti, e le 10 prove migliori stavano entro 0,3.
  Ho contato un effetto come reale solo se era più del doppio della sua variabilità, e ho ricontrollato le finaliste con un secondo seed.
- **Il learning rate da solo spiegava circa il 74% della variabilità del CER**, e il CER all'epoca 10 prevedeva già
  quello finale (rho 0,72). Per questo fermare presto le prove brutte era sicuro.
- **Provare dove girerà.** Il primo export passava tutti i controlli in locale ma il server di valutazione lo rifiutava,
  molto probabilmente per il limite di 512 MiB di memoria GPU. Far girare la CNN a blocchi dentro il grafo ONNX ha risolto.

## Modello finale

- **CNN** su tutta l'immagine: blocchi residui, canali 96-192-384, SiLU, pooling 2×2 appreso, dropout 0,2.
  L'ultimo pooling riduce solo l'altezza, così ogni colonna diventa uno dei 40 token.
- **Transformer encoder–decoder**: d_model 256, 8 teste, feed-forward 768, GELU, positional encoding imparabile,
  1 layer di encoder × 2, 1 layer di decoder × 4.
- **Training**: AdamW, warmup + LR coseno, teacher forcing, data augmentation su GPU (geometria, distorsione elastica,
  spessore del tratto, sfocatura, sfondo, contrasto, rumore; dimezzata nell'ultimo 20% delle epoche), parole sintetiche,
  ribilanciamento, 200 epoche su train + validation.
- **Inferenza**: decoding autoregressivo greedy. 1917 nodi ONNX, circa 18 MiB.

## Metodo

- **Ricerca di architettura e iperparametri con Optuna (TPE)**, con pruning all'epoca 20, una zona esclusa dove il
  training collassava sempre (warmup 0: 11 collassi su 11) e "fughe" verso zone lontane dopo 12 prove senza record.
- **Quattro GPU insieme** (GTX 1050 Ti, Radeon 780M con ROCm, Colab T4/L4/A100) con una coda condivisa, checkpoint e
  ripresa automatica. Ogni GPU nuova veniva calibrata su una prova nota prima di usarne i numeri.

Tutta la storia, passo per passo e con i numeri: [docs/percorso.md](docs/percorso.md).

## Repository

```
notebook/HTR.ipynb   notebook di training del modello finale (commenti in italiano)
docs/percorso.md     tutto il percorso, passo per passo (inglese: docs/journey.md)
img/                 parole sintetiche e analisi degli errori
```

Per eseguire il notebook: aprilo su Colab o in locale con PyTorch e una GPU. La prima cella scarica le parole IAM già
preparate e la libreria di supporto data con il compito. Con 30 epoche si arriva a circa 3,8% di CER sul validation;
200 epoche richiedono circa 12 ore su una L4. Il modello allenato non è incluso.

## Crediti

Il notebook baseline di partenza, la libreria di supporto e il server di valutazione sono stati forniti con il compito.
Le modifiche e le analisi descritte qui sono mie.

**Dataset:** U.-V. Marti e H. Bunke, *The IAM-database: An English Sentence Database for Off-line Handwriting
Recognition*, IJDAR 5, 39–46 (2002). IAM Handwriting Database 3.0, CC BY-NC 4.0. La repository non contiene dati;
le immagini in `img/` mostrano poche parole ritagliate, a scopo illustrativo.
