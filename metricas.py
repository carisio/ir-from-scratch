import pandas as pd
import math

def precisao_recall(docs_retornados, docs_relevantes, k=None):
    """
        Dado um conjunto de documentos retornados e de documentos relevantes,
        calcula a precisão e o recall em k para uma query.

        docs_retornados -- Objeto Series contendo os documentos retornados ORDENADOS
        docs_relevantes -- Objeto Series contendo os documentos relevantes
        k -- No cálculo da precisão e recall, indica até que posição dos documentos
                retornados deve ser considerada.

        Se k = None, toda a lista de documentos retornados é considerada. Se k != None,
        considera apenas os k'éssimos primeiros documentos retornados.
        Para o cálculo da precisão, se k = None, considera no denominador o total de documentos retornados
    """
    if k is None:
        k = len(docs_retornados)
    docs_retornados_em_k = list(docs_retornados)[:k]
    docs_relevantes = set(docs_relevantes)
    docs_retornados_em_k_relevantes = set(docs_retornados_em_k) & docs_relevantes

    precisao = len(docs_retornados_em_k_relevantes)/max(k, 1)
    recall = 0 if len(docs_relevantes) == 0 else len(docs_retornados_em_k_relevantes)/len(docs_relevantes)

    return precisao, recall

def mrr(docs_retornados, docs_relevantes, k=None):
    """
        Calcula o MRR (Mean Reciprocal Rank) para uma query.

        docs_retornados -- Objeto Series contendo os documentos retornados ORDENADOS
        docs_relevantes -- Objeto Series contendo os documentos relevantes
    """
    if k is None:
        k = len(docs_retornados)
        
    relevantes = set(docs_relevantes)
    for rank, documento in enumerate(list(docs_retornados)[:k], start=1):
        if documento in relevantes:
            return 1.0 / rank
    return 0.0


def average_precision_at_k(docs_retornados, docs_relevantes, k):
    """Calcula AP@k, dividindo pelo total de documentos relevantes da query.

    O MAP@k é a média dos valores AP@k de todas as queries.
    """
    relevantes = set(docs_relevantes)
    if not relevantes:
        return 0.0

    encontrados = set()
    soma_precisoes = 0.0
    acertos = 0
    for rank, documento in enumerate(list(docs_retornados)[:k], start=1):
        if documento in relevantes and documento not in encontrados:
            encontrados.add(documento)
            acertos += 1
            soma_precisoes += acertos / rank

    return soma_precisoes / len(relevantes)

def dcg(doc_retornados, doc_relevantes, k=None, debug=True, truncar_score=True):
    """
        Calcula DCG@k para uma query.

        doc_retornados -- É uma lista de keys de documentos. A posição do documento na lista
            indica a ordem
        docs_relevantes -- É um dict cuja chave é a key e um documento relevante e o valor
            é o seu score
        k -- Indica até que posição dos documentos retornados deve ser considerada.
        debug -- Indica se é pra imprimir o cálculo intermediário
        truncar_score -- Se True, trunca o score para inteiro.
    """
    dcg = 0
    doc_retornados = doc_retornados if k is None else doc_retornados[:k]
    for rank, doc_id in enumerate(doc_retornados, 1):
        # Relevância do documento
        rel = doc_relevantes.get(doc_id, 0)
        # Cálculo do ganho. Aproximação trec_eval usa diretamente a relevância
        gain = rel if not truncar_score else int(rel)
        dcg_i = gain / math.log2(rank + 1)
        dcg += dcg_i
        if debug:
            print(doc_id, rank, dcg_i)

    if debug:
        print('\n')
    return dcg

def idcg(doc_retornados, doc_relevantes, k=None, debug=True, truncar_score=True):
    """
        Calcula iDCG@k para uma query.

        doc_retornados -- É uma lista de keys de documentos. A POSIÇÃO do documento na lista
            indica a ORDEM
        docs_relevantes -- É um dict cuja chave é a key e um documento relevante e o valor
            é o seu score
        k -- Indica até que posição dos documentos retornados deve ser considerada.
        debug -- Indica se é pra imprimir o cálculo intermediário
        truncar_score -- Se True, trunca o score para inteiro
    """
    # Em um ranking ideal, basta ordenar os documentos por relevância.
    doc_retornados_ideal = sorted(
        doc_relevantes,
        key=lambda documento: doc_relevantes[documento],
        reverse=True,
    )

    return dcg(doc_retornados_ideal, doc_relevantes, k, debug, truncar_score)

def ndcg(resultado_pesquisa, qrels, col_resultado_doc_key, col_qrels_doc_key, col_qrels_score, k=None, debug=True, truncar_score=True):
    """
        Calcula o nDCG@k para uma query

        resultado_pesquisa -- DataFrame Pandas com o resultado da pesquisa. Considera que
            o DataFrame está ORDENADO de acordo com os documentos retornados
        qrels -- DataFrame Pandas com o qrels

        col_resultado_doc_key -- indica a KEY do documento retornado.
        col_qrels_doc_key -- indica a KEY de um documento associado a query.
        col_qrels_score -- indica a relevância do documento para aquela query. Quanto maior, mais relevante.

        k -- Indica até que posição dos documentos retornados deve ser considerada.
        debug -- Indica se é pra imprimir o cálculo intermediário
        truncar_score -- Se True, trunca o score para inteiro
    """
    doc_retornados = resultado_pesquisa[col_resultado_doc_key].tolist()
    doc_relevantes = dict(zip(qrels[col_qrels_doc_key], qrels[col_qrels_score]))

    dcg_val = dcg(doc_retornados, doc_relevantes, k, debug, truncar_score)
    idcg_val = idcg(doc_retornados, doc_relevantes, k, debug, truncar_score)
    return 0 if idcg_val == 0 else dcg_val/idcg_val

def metricas(resultado_pesquisa, qrels,
             col_resultado_query_key="QUERY_KEY",
             col_resultado_doc_key="DOC_KEY",
             col_resultado_rank="RANK",
             col_qrels_query_key="QUERY_KEY",
             col_qrels_doc_key="DOC_KEY",
             col_qrels_score="SCORE",
             k=[5, 10], debug=False, truncar_score=True):
    """
        Calcula um conjunto de métricas para um resultado de pesquisa e um conjunto qrels.
        resultado_pesquisa -- DataFrame Pandas contendo o resultado das pesquisas.
        qrels -- DataFrame Pandas contendo o qrels

        Os parâmetros col_resultado_xxxx referem-se a nomes de colunas no DataFrame resultado_pesquisa:

        col_resultado_query_key -- indica a KEY da query.
        col_resultado_doc_key -- indica a KEY do documento retornado.
        col_resultado_rank -- indica a posição do documento retornado.

        Os parâmetros col_qrels_xxxx referem-se a nomes de colunas no DataFrame qrels:

        col_qrels_query_key -- indica a KEY da query que será testada.
        col_qrels_doc_key -- indica a KEY de um documento associado a query.
        col_qrels_score -- indica a relevância do documento para aquela query. Quanto maior, mais relevante.
    """
    # Mantém as queries originais, inclusive as que só têm documentos não relevantes.
    query_keys = qrels[col_qrels_query_key].unique()

    # Remove do qrels os resultados cujo score é 0.
    qrels = qrels[qrels[col_qrels_score] > 0]

    # Mantém a regra de truncamento usada pelo TREC_EVAL.
    if truncar_score:
        qrels = qrels[qrels[col_qrels_score].astype(float).astype(int) > 0]

    precisao_em_k = {valor_k: [0]*len(query_keys) for valor_k in k}
    recall_em_k = {valor_k: [0]*len(query_keys) for valor_k in k}
    ndcg_em_k = {valor_k: [0]*len(query_keys) for valor_k in k}
    mrr_em_k = {valor_k: [0]*len(query_keys) for valor_k in k}
    ap_em_k = {valor_k: [0]*len(query_keys) for valor_k in k}
    mrr_calculados = [0]*len(query_keys)

    # Agrupa uma vez para evitar filtrar os DataFrames inteiros para cada query.
    resultados_por_query = {
        query: grupo.sort_values(by=col_resultado_rank)
        for query, grupo in resultado_pesquisa.groupby(col_resultado_query_key)
    }
    qrels_por_query = {
        query: grupo
        for query, grupo in qrels.groupby(col_qrels_query_key)
    }

    for i_q_key, q_key in enumerate(query_keys):
        resultado_para_query = resultados_por_query.get(q_key)
        qrels_para_query = qrels_por_query.get(q_key)
        docs_retornados = (
            [] if resultado_para_query is None
            else resultado_para_query[col_resultado_doc_key].tolist()
        )
        docs_relevantes = (
            [] if qrels_para_query is None
            else qrels_para_query[col_qrels_doc_key].tolist()
        )
        documentos_relevantes = set(docs_relevantes)
        relevancias = (
            {} if qrels_para_query is None
            else dict(zip(qrels_para_query[col_qrels_doc_key], qrels_para_query[col_qrels_score]))
        )

        primeiro_relevante = next(
            (rank for rank, documento in enumerate(docs_retornados, start=1)
             if documento in documentos_relevantes),
            None,
        )

        for valor_k in k:
            p_em_k, r_em_k = precisao_recall(docs_retornados, docs_relevantes, valor_k)
            precisao_em_k[valor_k][i_q_key] = p_em_k
            recall_em_k[valor_k][i_q_key] = r_em_k
            dcg_val = dcg(docs_retornados, relevancias, valor_k, debug, truncar_score)
            idcg_val = idcg(docs_retornados, relevancias, valor_k, debug, truncar_score)
            ndcg_em_k[valor_k][i_q_key] = 0 if idcg_val == 0 else dcg_val / idcg_val
            mrr_em_k[valor_k][i_q_key] = (
                1.0 / primeiro_relevante
                if primeiro_relevante is not None and primeiro_relevante <= valor_k
                else 0.0
            )
            ap_em_k[valor_k][i_q_key] = average_precision_at_k(
                docs_retornados, docs_relevantes, valor_k
            )
        mrr_calculados[i_q_key] = (
            0.0 if primeiro_relevante is None else 1.0 / primeiro_relevante
        )

    pd_metricas = pd.DataFrame({'QUERY_KEY': query_keys})

    # Insere as métricas na ordem: precisão, recall, nDCG, MRR:
    for valor_k in k:
        pd_metricas[f'P@{valor_k}'] = precisao_em_k[valor_k]
    for valor_k in k:
        pd_metricas[f'R@{valor_k}'] = recall_em_k[valor_k]
    for valor_k in k:
        pd_metricas[f'nDCG@{valor_k}'] = ndcg_em_k[valor_k]
    for valor_k in k:
        pd_metricas[f'MRR@{valor_k}'] = mrr_em_k[valor_k]
    for valor_k in k:
        pd_metricas[f'AP@{valor_k}'] = ap_em_k[valor_k]
    # As colunas AP@k são por query; a média de cada coluna é MAP@k.
    pd_metricas[f'MRR'] = mrr_calculados

    return pd_metricas


# Funções para plotar métricas
def histograma_metricas(df, metrica_1='P@10', metrica_2='R@10', metrica_3='MRR@10', metrica_4='nDCG@10', ylim=None, bins=10):
    import matplotlib.pyplot as plt
    import seaborn as sns
    import numpy as np

    plt.figure(figsize=(12, 8))

    cores_seaborn = sns.color_palette('deep')
    alpha = 1
    
    plt.subplot(2, 2, 1)
    plt.hist(df[metrica_1], bins=np.linspace(0, 1, bins+1), color=cores_seaborn[0], alpha=alpha)
    plt.title(f'Histograma de {metrica_1}')
    plt.xlabel('Valor')
    plt.ylabel('Frequência')
    plt.xlim(0, 1)
    if ylim is not None:
        plt.ylim(ylim[0], ylim[1])
    
    plt.subplot(2, 2, 2)
    plt.hist(df[metrica_2], bins=np.linspace(0, 1, bins+1), color=cores_seaborn[1], alpha=alpha)
    plt.title(f'Histograma de {metrica_2}')
    plt.xlabel('Valor')
    plt.ylabel('Frequência')
    plt.xlim(0, 1)
    if ylim is not None:
        plt.ylim(ylim[0], ylim[1])
    
    plt.subplot(2, 2, 3)
    plt.hist(df[metrica_3], bins=np.linspace(0, 1, bins+1), color=cores_seaborn[2], alpha=alpha)
    plt.title(f'Histograma de {metrica_3}')
    plt.xlabel('Valor')
    plt.ylabel('Frequência')
    plt.xlim(0, 1)
    if ylim is not None:
        plt.ylim(ylim[0], ylim[1])
    
    plt.subplot(2, 2, 4)
    plt.hist(df[metrica_4], bins=np.linspace(0, 1, bins+1), color=cores_seaborn[3], alpha=alpha)
    plt.title(f'Histograma de {metrica_4}')
    plt.xlabel('Valor')
    plt.ylabel('Frequência')
    plt.xlim(0, 1)
    if ylim is not None:
        plt.ylim(ylim[0], ylim[1])
    
    plt.tight_layout()
    plt.show()

def boxplot_metricas(df, metricas=['P@10', 'R@10', 'MRR@10', 'nDCG@10']):
    import seaborn as sns

    df_melted = df.melt(value_vars=metricas, var_name='metric', value_name='value')

    plt.figure(figsize=(12, 6))
    sns.boxplot(x='metric', y='value', data=df_melted)
    plt.xticks(rotation=45)
    plt.xlabel('Métrica')
    plt.ylabel('Valor')
    plt.title('Boxplot das Métricas')
    plt.show()
