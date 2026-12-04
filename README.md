# IR from Scratch

Este repositório reúne três módulos Python para recuperação de informação: pré-processamento de texto, busca lexical com BM25 e cálculo de métricas de avaliação.

**Autor:** Leandro Carísio Fernandes

## Módulos

### `formatador.py`

Funções para limpar conteúdo textual, especialmente HTML:

- `remove_html(texto)`: remove tags HTML e entidades `&nbsp;`.
- `remove_html_and_numbers(texto)`: remove números e, em seguida, tags HTML e `&nbsp;`.
- `html_to_plain_text(texto)`: remove tags HTML e substitui tags de parágrafo por quebras de linha. Para valores ausentes do pandas, retorna texto vazio.

O módulo pode ser usado diretamente ou para preparar os textos antes da tokenização do BM25.

### `bm25.py`

Implementa um índice invertido e o ranqueador BM25:

- `tokenizador_pt`: converte para minúsculas, remove acentos e pontuação, tokeniza em português, remove stopwords e aplica o stemmer RSLP.
- `tokenizador_pt_remove_html` e `tokenizador_pt_remove_html_e_num`: aplicam as respectivas limpezas do `formatador.py` antes da tokenização.
- `IndiceInvertido`: armazena, por token, os documentos em que ocorre e sua frequência. Pode ser populado por arquivos JSONL, DataFrames ou listas de objetos, usando funções fornecidas pelo usuário para extrair o ID e o conteúdo. Também permite salvar e carregar o índice com pickle.
- `BM25`: calcula scores para consultas sobre um `IndiceInvertido` e mantém em cache os scores por token. `pesquisar(query)` retorna uma lista de tuplas `(id_documento, score)`, ordenada do maior para o menor score.

Os parâmetros padrão do ranqueador são `k1=0.9`, `b=0.4` e `bias_idf=0`. `k1` controla a saturação da frequência do termo, `b` controla a normalização pelo tamanho do documento e `bias_idf` ajusta o cálculo de IDF.

### `metricas.py`

Calcula métricas de IR a partir de um run e de qrels em DataFrames pandas. A função principal é `metricas(...)`; ela retorna uma linha por consulta.

As colunas incluem:

- Precisão (`P@k`) e recall (`R@k`)
- nDCG (`nDCG@k`)
- Reciprocal Rank com cutoff (`MRR@k`) e MRR sem cutoff (`MRR`)
- Average Precision por consulta (`AP@k`); a média entre consultas é MAP@k

`MRR` sem cutoff considera a primeira resposta relevante em qualquer posição do ranking. Esse é o comportamento padrão da medida `recip_rank` no estilo `trec_eval`/`pytrec_eval` e nos exemplos de avaliação do Pyserini quando não se limita a profundidade do ranking. `MRR@k` é a variante com limite de posição. Consulte a documentação do [pytrec_eval](https://github.com/cvangysel/pytrec_eval) e os [exemplos de avaliação do Pyserini](https://github.com/castorini/pyserini/blob/master/docs/experiments-msmarco-v2.md).

O módulo também fornece `histograma_metricas` e `boxplot_metricas` para visualizar resultados.

## Instalação

Com Python instalado, instale as dependências usadas pelos módulos:

```bash
pip install pandas nltk unidecode tqdm matplotlib seaborn numpy
```

O `formatador.py` usa pandas para tratar valores ausentes em `html_to_plain_text`. O `bm25.py` usa NLTK, Unidecode e tqdm; ao importar o módulo, ele solicita ao NLTK os recursos `punkt`, `stopwords` e `rslp`. O `metricas.py` usa pandas para os cálculos; as bibliotecas de gráficos são usadas pelas funções de visualização.

## Exemplo: preparar e pesquisar um corpus

```python
from bm25 import BM25, IndiceInvertido, tokenizador_pt

documentos = [
    {"id": "doc-1", "texto": "O tribunal analisou a norma jurídica."},
    {"id": "doc-2", "texto": "A legislação trata de direito tributário."},
]

indice = IndiceInvertido(tokenizar=tokenizador_pt)
indice.adiciona_objetos(
    documentos,
    lambda documento: (documento["id"], documento["texto"]),
)

buscador = BM25(indice, k1=0.9, b=0.4)
resultados = buscador.pesquisar("norma do tribunal")
print(resultados)  # [(id_documento, score), ...], em ordem decrescente de score
```

Para indexar conteúdo HTML, escolha `tokenizador_pt_remove_html` ou `tokenizador_pt_remove_html_e_num` ao criar o índice.

## Exemplo: calcular métricas

O run deve ter uma linha por documento recuperado, com sua query, documento e rank (1 é a primeira posição). Os qrels devem ter uma linha por par query-documento, com o score de relevância.

```python
import pandas as pd
from metricas import metricas

run = pd.DataFrame([
    {"QUERY_KEY": "q1", "DOC_KEY": "doc-1", "RANK": 1},
    {"QUERY_KEY": "q1", "DOC_KEY": "doc-2", "RANK": 2},
])

qrels = pd.DataFrame([
    {"QUERY_KEY": "q1", "DOC_KEY": "doc-1", "SCORE": 2},
    {"QUERY_KEY": "q1", "DOC_KEY": "doc-2", "SCORE": 1},
])

por_consulta = metricas(run, qrels, k=[5, 10])
map_10 = por_consulta["AP@10"].mean()
print(por_consulta)
print(f"MAP@10: {map_10:.4f}")
```

Os nomes das colunas podem ser configurados com `col_resultado_query_key`, `col_resultado_doc_key`, `col_resultado_rank`, `col_qrels_query_key`, `col_qrels_doc_key` e `col_qrels_score`. O argumento `k` aceita uma lista de posições, por exemplo `[5, 10, 20]`.

Por padrão, `truncar_score=True`: os scores de relevância dos qrels são convertidos para inteiros e os que ficam zero após o truncamento não são considerados relevantes. Esse tratamento reproduz a interpretação de níveis inteiros de relevância usada por ferramentas no padrão `trec_eval`, como `pytrec_eval`. Use `truncar_score=False` para manter os scores fracionários. O argumento `debug=True` imprime os valores intermediários do cálculo de DCG.

## Persistir um índice invertido

```python
# Salvar
indice.to_pickle("indice.pkl")

# Carregar em uma nova instância
indice_carregado = IndiceInvertido()
indice_carregado.from_pickle("indice.pkl")
```

O arquivo pickle deve ser carregado somente de uma fonte confiável.
