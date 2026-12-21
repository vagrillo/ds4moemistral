# Specifiche di Implementazione: Espansione Dinamica del Budget di Esperti per Mistral 5 Nano

**Documento tecnico — Routing Ibrido Layer-Scoped per MoE Sparse**

> **Nota all'implementazione (fork ds4).** Questo documento è la specifica
> originale della tecnica; l'implementazione in questo fork è nativa in ds4,
> non in vLLM (Sezione 5): opzione `--moe-expand` (kernel CUDA in
> `ds4_mistral5_cuda.cuh`, riferimento esatto CPU in `ds4.c`, suite di parità
> in `tests/test_mistral5_parity.py`). Default implementativi: soglia
> `T = 0.80`, budget `N = 20`, **tutti i layer MoE** (la specifica del paper
> confina l'espansione alla seconda metà dei layer: riproducibile con
> `--moe-expand-layers 14`), decadimento `0.99 → 0.50`, rinormalizzazione
> obbligatoria. Metal non è supportato: l'espansione gira su CUDA mono-GPU,
> con `--cpu` come riferimento.


## 1. Obiettivo e Ambito

Applicare la tecnica di **Layer-Scoped Expert-Budget Expansion** (Agrillo, 2026) a **Mistral 5 Nano (95B-A7B)**. L'intervento è **training-free e inference-only**: si modifica esclusivamente il comportamento del router a runtime, senza alterare i pesi del modello.

L'espansione viene confinata al **50% dei layer MoE** (14 layer su 28), selezionati come **blocco contiguo tardivo** secondo la strategia validata nel paper di riferimento.


## 2. Mappa dei Layer MoE di Mistral 5 Nano

Mistral 5 Nano ha **72 sublayer Megatron-style**: 32 mixer DeltaProduct (`M`), 8 attenzioni sparse (`*`), **28 layer MoE (`E`)** e 4 FFN dense (`-`). Il pattern ibrido è:

```
M-M-M*EMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEM*EMEM-M-
```

I 28 layer `E` sono gli unici che contengono un router con **512 esperti instradati, top-10 nativo**. Ogni `E` è memorizzato sull'indice del mixer che lo precede (`shortcut_moe_pos1: true`), quindi i layer MoE non sono contigui nell'indice assoluto dei layer.

### Selezione del 50% dei layer MoE

**Criterio**: prendere gli **ultimi 14 layer MoE** nella sequenza dei 28 `E` (ovvero la seconda metà del blocco MoE). Poiché il pattern `EMEMEM...` si estende nella parte centrale e tardiva della rete, questi 14 layer corrispondono agli strati più profondi dove il routing ha maggiore impatto sulla traiettoria di ragionamento.

**Procedura di identificazione**:
1. Estrarre dal `hybrid_layer_pattern` tutti gli indici di sublayer che contengono `E`.
2. Ordinare gli indici in ordine crescente.
3. Selezionare i **14 indici più alti** (la seconda metà).
4. Mappare ciascun indice `E` al layer effettivo del checkpoint usando la regola `shortcut_moe_pos1` (l'`E` condivide l'indice con il mixer che lo precede).

Il risultato è un insieme di 14 indici di layer (es. un intervallo contiguo nella numerazione dei layer effettivi) su cui verrà attivata l'espansione. **Tutti gli altri 14 layer MoE** (la prima metà) continuano a operare con il routing nativo **top-10**.

> **Nota**: i valori esatti degli indici dipendono dalla convenzione di numerazione del checkpoint (`params.json`). La procedura sopra è deterministica una volta letto il pattern dal file di configurazione.


## 3. Parametri di Configurazione

| Parametro | Simbolo | Valore per Mistral 5 Nano | Note |
|---|---|---|---|
| Budget nativo per token | `K` | 10 | Configurazione ufficiale del router |
| Budget massimo espanso | `N` | 20 | Coerente con il paper (K=8 → N=20) |
| Soglia di probabilità relativa | `T` | 0.80 | Valore validato nel paper |
| Fattore di influenza iniziale | `α_start` | 0.99 | Primo esperto aggiunto (11°) |
| Fattore di influenza finale | `α_end` | 0.50 | Ultimo esperto ammesso (20°) |
| Decadimento | lineare | da 0.99 a 0.50 su 10 posizioni | Come nel paper |
| Normalizzazione post-espansione | — | **obbligatoria** | I pesi degli esperti attivi vengono rinormalizzati a somma 1 |
| Numero di layer espansi | — | 14 su 28 | Seconda metà dei layer MoE |
| Esperti condivisi | — | invariati (1) | L'esperto condiviso non è soggetto a routing |


## 4. Algoritmo di Routing Espanso (Specifica Funzionale)

La modifica si applica **solo ai 14 layer selezionati**. Per ogni token, all'interno di un layer espanso, il router esegue i seguenti passi in sequenza.

### 4.1 Calcolo degli score

Il router legge le **3.072 dimensioni di input** e calcola uno score per ciascuno dei **512 esperti** tramite la funzione di scoring nativa (sigmoid con bias di bilanciamento del carico). Gli score vengono ordinati in ordine decrescente.

### 4.2 Nucleo stabile (top-10 garantito)

I **primi 10 esperti** nell'ordinamento sono **sempre attivati**, con i pesi originali prodotti dal router. Questo nucleo stabile preserva la base di qualità e stabilità del modello.

### 4.3 Selezione dinamica dei candidati (posizioni 11–20)

Per ciascun candidato nella fascia di ranking **11°–20°**, si applica la **soglia di probabilità relativa**:

- Si calcola la **soglia** come `score_del_10°_esperto × T`, con `T = 0.80`.
- Un candidato viene **ammesso** solo se il suo score **supera la soglia**.
- Il candidato **non ammesso** viene scartato, indipendentemente dal numero totale di esperti attivi.

Questo produce un numero variabile di esperti aggiuntivi per token (da 0 a 10), in funzione della distribuzione degli score. La soglia è **dinamica e relativa**: se il 10° esperto ha uno score alto, la soglia è alta e pochi candidati passano; se lo score del 10° è più basso, più candidati superano la soglia.

> **Vincolo di sicurezza**: il numero minimo di esperti attivi è **10** (il nucleo stabile); il massimo è **20**. Non è possibile scendere sotto K né superare N.

### 4.4 Scalatura progressiva dei pesi aggiunti

Per gli esperti ammessi (posizioni 11°–20°), il peso viene moltiplicato per un **fattore di influenza a decadimento lineare** che dipende dalla posizione nel ranking:

- **11° posizione** (primo aggiunto): fattore **0.99**.
- **20° posizione** (ultimo ammesso): fattore **0.50**.
- Posizioni intermedie: interpolazione lineare tra 0.99 e 0.50.

Il fattore di decadimento si applica **solo ai pesi degli esperti aggiuntivi**; i pesi del nucleo top-10 restano invariati. La scalatura riduce l'influenza dei nuovi esperti sulla somma pesata finale, prevenendo l'introduzione di rumore da esperti a basso score.

### 4.5 Normalizzazione dei pesi

Dopo la selezione e la scalatura, i pesi di **tutti gli esperti attivi** (nucleo + aggiunti) vengono **rinormalizzati** in modo che la loro somma sia pari a 1. Questo passaggio è **critico**: senza rinormalizzazione, la scala dell'output del layer MoE varierebbe in funzione del numero di esperti attivati, destabilizzando la rete.

### 4.6 Combinazione degli output

Gli output degli esperti attivi vengono combinati tramite **somma pesata** con i pesi normalizzati. Il risultato viene poi passato attraverso la **RMSNorm** prevista dall'architettura prima della proiezione di ritorno alle 3.072 dimensioni originali. L'esperto condiviso continua a essere elaborato separatamente e non è soggetto a questa modifica.


## 5. Integrazione nel File di Routing

Il punto di intervento è la funzione di routing nel file `moe.py` del fork vLLM di Mistral (percorso: `vllm/models/mistral/mistral_large5/nvidia/moe.py`).

### Responsabilità della funzione modificata

La funzione di routing deve:

1. **Ricevere** gli score dei 512 esperti per il layer corrente e l'identificativo del layer.
2. **Verificare** se il layer appartiene all'insieme dei 14 layer espansi.
   - **Se no**: eseguire il routing nativo top-10 senza modifiche.
   - **Se sì**: applicare la procedura della Sezione 4 (nucleo top-10 → soglia → ammissione dinamica → scalatura → normalizzazione).
3. **Restituire** gli indici degli esperti attivi e i pesi normalizzati, con un numero variabile di esperti (tra 10 e 20) per i layer espansi, e esattamente 10 per i layer non espansi.

### Parametri di runtime

La configurazione deve essere **iniettabile a runtime** (senza ricompilazione) per consentire esperimenti controllati. I parametri minimi da esporre sono: `expanded_layers` (insieme di indici), `N` (budget massimo), `T` (soglia), `α_start`, `α_end`. Il valore `K=10` è invariato e letto dalla configurazione del modello.


## 6. Considerazioni su Prestazioni e Stabilità

### 6.1 Costo computazionale variabile

Il numero di esperti attivi per token è **variabile** (10–20) nei layer espansi. Questo introduce una **imprevedibilità computazionale** per token, assente nel routing nativo a budget fisso. In fase di pianificazione delle risorse, il caso peggiore è **N=20 esperti per token** su 14 layer, che raddoppia il carico di calcolo degli esperti in quei layer rispetto al nativo. Il caso medio dipende dalla distribuzione degli score e dalla soglia `T`; con `T=0.80`, il paper riporta una riduzione complessiva della latenza end-to-end del **10.9%** nonostante l'espansione, grazie alla **riduzione dei token di ragionamento** (Sezione 6.3).

### 6.2 Stabilità numerica

La **rinormalizzazione obbligatoria** dei pesi (Sezione 4.5) è il principale presidio di stabilità. Senza di essa, la varianza dell'output del layer MoE aumenterebbe al variare del numero di esperti attivi. La scalatura progressiva (0.99 → 0.50) contribuisce ulteriormente a limitare l'impatto dei candidati a basso score.

### 6.3 Effetto atteso: Succinct Convergence

Il fenomeno previsto è la **succinct convergence**: a parità di accuratezza finale, il modello raggiunge la stessa conclusione corretta attraverso **traiettorie di ragionamento più brevi**. Nel paper di riferimento (Qwen3.6-35B-A3B, MMLU-Pro, layer 27–39, N=20, T=0.8), la riduzione media dei token di ragionamento è dell'**8.5%** (mediana 2.7%) e la latenza end-to-end del **10.9%**, con accuratezza statisticamente indistinguibile dal routing nativo (600/714 vs 603/714; p=0.77).

**Avvertenza**: questi risultati sono specifici per Qwen3.6-35B-A3B. Su Mistral 5 Nano l'effetto deve essere **misurato sperimentalmente**; l'architettura ibrida (DeltaProduct + MQA + MoE latente) e il routing sigmoideo nativo possono produrre dinamiche diverse.

### 6.4 Calibrazione sperimentale

I parametri `T`, `N` e l'ampiezza dell'intervallo di layer sono **iperparametri critici**:

- **`T` troppo alto**: la soglia è severa, pochi candidati vengono ammessi; l'effetto di espansione si attenua e il comportamento si avvicina al nativo.
- **`T` troppo basso**: molti candidati superano la soglia; il costo computazionale cresce senza garanzia di beneficio qualitativo.
- **Intervallo di layer troppo ampio o troppo ristretto**: l'effetto di succinct convergence è confinato ai layer tardivi; estendere l'espansione a layer precoci può introdurre instabilità senza guadagni di efficienza.

Si raccomanda di iniziare con l'intervallo qui specificato (14 layer, seconda metà dei MoE) e `T=0.80`, quindi valutare l'effetto su un benchmark di ragionamento (es. MMLU-Pro o un sottoinsieme) prima di estendere o raffinare la configurazione.


## 7. Riepilogo delle Specifiche

| Voce | Specifica |
|---|---|
| Modello target | Mistral 5 Nano (95B-A7B), 28 layer MoE, top-10 nativo |
| Layer espansi | 14 su 28 (seconda metà dei layer MoE, blocco contiguo tardivo) |
| Budget nativo `K` | 10 |
| Budget massimo `N` | 20 |
| Soglia relativa `T` | 0.80 |
| Decadimento influenza | Lineare, 0.99 (11°) → 0.50 (20°) |
| Normalizzazione | Obbligatoria, somma pesi = 1 |
| Esperto condiviso | Invariato, non soggetto a routing |
| Modifica | Training-free, inference-only |
| Punto di intervento | Funzione di routing in `moe.py` (fork vLLM Mistral) |
| Effetto atteso | Riduzione token di ragionamento a parità di accuratezza (da verificare su Nano) |

---

*Documento basato su: Agrillo, V. (2026). "Layer-Scoped Expert-Budget Expansion Discovers Succinct Convergence in Sparse Mixture-of-Experts Reasoning." Zenodo; Raschka, S. "Mistral 5 Nano Preview 95B-A7B Architecture"; specifiche di layering da `params.json` di Mistral 5 Nano.*
