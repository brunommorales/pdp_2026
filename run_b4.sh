#!/usr/bin/env bash
# Lanca e acompanha a bateria B4 (2 GPUs por celula, num no) da v2, sozinho.
# Preparada em 14/11/2026; o plano e lanca-la pelo v2/run_b5.sh (B4 junto com a B5). Mesmo protocolo da B1-B3 (mesmo codigo conferido
# pelo sha256, mesmas 10 sementes, 200 epocas, lote 96 por GPU, LR x sqrt(2), mesmas
# 9.216 / 59.904 imagens por epoca). So entra quando chamada por aqui (ou pelo run_b5.sh):
# o vigia antigo e o run_b3 continuam vendo so B1..B3.
#
#   v2/run_b4.sh             verifica tudo e inicia o alimentador em segundo plano
#                            (sobrevive ao logout; rodar de novo nao duplica nada)
#   v2/run_b4.sh status      andamento: celulas prontas, na fila, em FALHA, jobs com erro
#   v2/run_b4.sh verificar   so as checagens + simulacao do proximo ciclo (nao submete)
#   v2/run_b4.sh parar       para o alimentador (os jobs ja submetidos continuam)
#   v2/run_b4.sh reabrir     tira a marca FALHA dos blocos da B4 para serem relancados
#
# Termina o que faltar de B1..B3 e depois lanca a B4 celula por celula (10 execucoes
# juntas por celula, cota de 16 GPUs run+pend por fila = 4 jobs rodando de 2 GPUs, as mais
# longas primeiro; celulas DDR que nao cabem em 24 h viram 2 blocos de 5 execucoes),
# regenera o relatorio de analise e para sozinho quando a B4 acaba. Log: logs/run_b4.log
# Para fazer B4 e B5 de uma vez, use v2/run_b5.sh.
exec "$(dirname "$(readlink -f "${BASH_SOURCE[0]}")")/baterias/alimenta.sh" B4 "$@"
