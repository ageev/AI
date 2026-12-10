[EN](README.md) | RU

# О чём это
Мой текущий AI-сетап:
- Asus GB10 - основной хост для LLM
- китайский мини-ПК на Intel N95, где живёт агент Гермес
- Synology NAS - docker-станция и хранилище
- Macbook - рабочая машина

Такой расклад позволяет при желании вообще отключить LLM-хосту (Spark) интернет. На всякий случай.

# TL;DR
1. Claude Code заставляет локальный AI блестеть:
  - ставит и сопровождает окружение: софт, отладка проблем и т.д.
  - **секреты не покидают LAN**: в локальном Vaultwarden есть отдельная Organization, где боты хранят свои секреты (и Claude никогда не читает их в свой контекст!)
  - пишет скиллы для Гермеса и помогает ему, когда тот буксует.
  - у Claude жёсткие ограждения: никогда не читать ничего приватного/конфиденциального и немедленно сообщать об инцидентах (пара мелких была - см. [PRIVACY.ru.md](PRIVACY.ru.md)).
2. Локальный AI *почти* всегда проигрывает передовым облачным моделям. Даже лучшие локальные LLM часто заваливают базовые задачи. НО схема, где Claude - недоверенный мозг, а локальная LLM - (глупый) доверенный исполнитель, на удивление эффективна!
3. Speculative Decoding (MTP, DFlash и т.п.) - отстой. TPS (токены в секунду) поднимает, с чистой генерацией текста и кодом дружит, но на многих реальных агентских задачах подводит наглухо - см. [журнал провалов](spark/README.ru.md).
4. Агент Гермес отлично работает через Telegram и даёт всей семье почувствовать силу локального (доверенного) AI.

## Самые ходовые юзкейсы:
- **учёт калорий** - шлю Гермесу фото обеда, он считает белки и калории; текущие счётчики вижу на Android-виджете. Результат: минус 5 кг за 2 месяца! Обезличенные исходники: скилл [`skills/food-log/`](skills/food-log/) и виджет-пайплайн [`skills/food-widget/`](skills/food-widget/).
- **спортивный мониторинг** - 120+ параметров здоровья/сна/спорта с часов Garmin собираются в Home Assistant. После тренировки получаю полный разбор в Telegram. Бег уже заметно улучшился! Ощущение личного тренера.
- **личный врач** - у Гермеса есть доступ к моим анализам крови, данным сна и ДНК.

# Карта репозитория

- [`spark/`](spark/README.ru.md) - сама коробка: железо, headless-режим, swap против OOM, журнал провалов specdec, фикс KVM/HDMI, рецепты запуска
- [`skills/`](skills/) - обезличенные боевые скиллы: у локального агента [`food-log`](skills/food-log/) + пайплайн Android-виджета [`food-widget`](skills/food-widget/), у облачного копилота [`confidential-data-handling`](skills/confidential-data-handling/) - его же гардрейлы; рабочая пара - [`work-servicenow`](skills/work-servicenow/) (как жить с федеративным SSO в тикетнице) и [`work-achievement-log`](skills/work-achievement-log/) (FY-лог, который выдерживает ревью); доки скиллов на английском - это язык рантайма агента
- [`benchmarks/`](benchmarks/) - бейкоффы моделей на Spark
- [`converters/`](converters/) - утилиты квантизации
- [`deepseek-unlock/`](deepseek-unlock/) - сток и абляция DeepSeek-V4.1 на одной копии весов в oMLX: режим выбирается в каждом запросе именем `model`, сток бит в бит, 97% скорости; с кодом плагина (EN)
- [`qwopus_abliterated.md`](qwopus_abliterated.md) - абляция Qwopus3.8-27B-Flash-V2: направления отказа по слоям с проекцией; без потерь на tool use и устойчивости к prompt injection (EN)
- [`usecases/`](usecases/) - end-to-end примеры (разбор МРТ)
- [`PRIVACY.ru.md`](PRIVACY.ru.md) - граница данных между облачным копилотом и локальным агентом

# Железо

Asus Aspire GX10 (клон DGX Spark / GB10), теперь в основном headless - детали, swap/OOM и фиксы в [`spark/`](spark/README.ru.md).

# LLM

## Текущий выбор (с 2026-07-18): Step-3.7-Flash

[`stepfun-ai/Step-3.7-Flash`](https://huggingface.co/stepfun-ai/Step-3.7-Flash-GGUF) - 196B MoE, 11B активных, нативный vision. Крутится как GGUF IQ4_XS (~98 GiB) через llama.cpp в docker: ctx 262144, 2 параллельных слота, KV-кэш q4_0, ~28 tok/s тёплого декода на GB10.

Почему победил:

- **Vision-слои.** Ежедневная агентская нагрузка мультимодальна; главная задача - учёт калорий по фото еды, и Step-3.7 читает тарелки и порции заметно лучше любого варианта Qwen3.6-27B, который тут гоняли.
- **MoE по размеру коробки.** 11B активных параметров на memory-bound машине декодят ~3x быстрее плотной 27B, а полные 196B держат качество ответов.
- **Бенчмарки врут, прод - нет.** Победитель бенча среди 27B-кандидатов провалил 2.5-часовой боевой прогон (повторял задачи, путал записи еды). Step-3.7 победил на реальной агентской работе. Полная история в [`benchmarks/`](benchmarks/qwen3.6-27b-spark-eval/).

Совет: держите served-model-name неизменным при смене моделей - прокси и конфиги агента не замечают подмены бэкенда.

## План Б: Qwopus

[`Jackrong/Qwopus3.6-27B-v2-FP8`](https://huggingface.co/Jackrong/Qwopus3.6-27B-v2-FP8) (дистилл Qwen3.6-27B на Opus-трейсах) через [vLLM](https://github.com/eugr/spark-vllm-docker) - предыдущая прод-модель и путь отката. Использовать авторский фикс chat template + `--tool-call-parser hermes`, `--gpu-memory-utilization 0.60`, без specdec (см. [журнал провалов](spark/README.ru.md)).

## Прежние фавориты

- Qwen3.6 27b NVFP4 + DFlash
- Abliterated GPT-OSS-120b [1](https://huggingface.co/batsclamp/Huihui-gpt-oss-120b-mxfp4-abliterated), [2](https://huggingface.co/justinjja/gpt-oss-120b-Derestricted-MXFP4) - быстрая на vLLM с полным контекстом (131k), детальные ответы уровня GPT4

## Интересные модели

- [Dark Desires](https://huggingface.co/ReadyArt/Dark-Desires-12B-v1.0-GGUF)
- [CWC](https://huggingface.co/CWClabs/CWC-Mistral-Nemo-12B-V2-q4_k_m)
   - любопытная медицинская модель с *альтернативным взглядом* на фарминдустрию (много аргументированной критики разных продуктов Big Pharma)

# Границы приватности

Этот сетап обслуживают два AI: облачный копилот, который проектирует, дебажит и учит, и локальный агент, который трогает настоящие данные. Правило асимметрично намеренно: облачный никогда не читает секреты, чаты, данные здоровья и память агента - работает только со структурой, счётчиками и статусами. Полный контракт и инструменты его соблюдения: [`PRIVACY.ru.md`](PRIVACY.ru.md).

# Ссылки
- Форум Nvidia https://forums.developer.nvidia.com/c/accelerated-computing/dgx-spark-gb10/dgx-spark-gb10/721
- Reddit-сообщества localLLM https://www.reddit.com/r/LocalLLM/ https://www.reddit.com/r/LocalLLaMA/
- Хорошие youtube-видео https://www.youtube.com/channel/UCajiMK_CY9icRhLepS8_3ug
- Бенчмарки моделей на Spark https://spark-arena.com/leaderboard
