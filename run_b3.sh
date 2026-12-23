#!/usr/bin/env bash
# Lanca e acompanha a bateria B3 (8 GPUs por celula) da v2, sozinho, sem precisar de mais nada.
#
#   v2/run_b3.sh             verifica tudo e inicia o alimentador em segundo plano
#                            (sobrevive ao logout; rodar de novo nao duplica nada)
#   v2/run_b3.sh status      andamento: celulas prontas, na fila, em FALHA, jobs com erro
#   v2/run_b3.sh verificar   so as checagens + simulacao do proximo ciclo (nao submete)
#   v2/run_b3.sh parar       para o alimentador (os jobs ja submetidos continuam)
#   v2/run_b3.sh reabrir     tira a marca FALHA dos blocos da B3 para serem relancados
#
# O que ele faz: confere que o codigo e o mesmo da B1, containers, dados, pesos e que o
# Slurm aceita o pedido; termina o que faltar das baterias anteriores e depois lanca a
# B3 celula por celula (10 execucoes juntas por celula, cota de 16 GPUs por fila, as mais
# longas primeiro, relanca bloco incompleto, FALHA apos 3 jobs sem progresso), regenera o
# relatorio de analise e para sozinho quando a B3 acaba. Log: logs/run_b3.log
# Se o login reiniciar, basta rodar de novo. Pode rodar junto com o vigia e com o outro
# run_bK (inclusive em outro login): o ciclo de submissao tem trava, nada sai em dobro.
exec "$(dirname "$(readlink -f "${BASH_SOURCE[0]}")")/baterias/alimenta.sh" B3 "$@"
