# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Mykhailo Zvir
"""Surface forms the synthetic generator writes, per language.

Public entities carry their Wikidata id (verified, see data/kb/seeds.json); the forms are how posts actually
name them: abbreviations, old spellings (Kiev, Odessa, Kharkov), and the locative case for places, with the
preposition kept outside the span. People are **fictional**: invented first-name and surname pairs, never
linked, written in each language's spelling. Four organisations are invented as well (NIL in Wikidata).
"""

from __future__ import annotations

# key -> (qid, type, {lang: [nominative forms]})
PUBLIC: dict[str, tuple[str, str, dict[str, list[str]]]] = {
    "kyiv": ("Q1899", "Location", {"uk": ["Київ"], "ru": ["Киев"], "en": ["Kyiv", "Kiev"], "it": ["Kiev", "Kyiv"], "pl": ["Kijów"]}),
    "lviv": ("Q36036", "Location", {"uk": ["Львів"], "ru": ["Львов"], "en": ["Lviv", "Lvov"], "it": ["Leopoli", "Lviv"], "pl": ["Lwów"]}),
    "kharkiv": ("Q42308", "Location", {"uk": ["Харків"], "ru": ["Харьков"], "en": ["Kharkiv", "Kharkov"], "it": ["Kharkiv"], "pl": ["Charków"]}),
    "odesa": ("Q1874", "Location", {"uk": ["Одеса"], "ru": ["Одесса"], "en": ["Odesa", "Odessa"], "it": ["Odessa"], "pl": ["Odessa"]}),
    "dnipro": ("Q48256", "Location", {"uk": ["Дніпро"], "ru": ["Днепр"], "en": ["Dnipro"], "it": ["Dnipro"], "pl": ["Dniepr"]}),
    "zaporizhzhia": ("Q157835", "Location", {"uk": ["Запоріжжя"], "ru": ["Запорожье"], "en": ["Zaporizhzhia"], "it": ["Zaporizhzhia"], "pl": ["Zaporoże"]}),
    "mykolaiv": ("Q41572", "Location", {"uk": ["Миколаїв"], "ru": ["Николаев"], "en": ["Mykolaiv"], "it": ["Mykolaiv"], "pl": ["Mikołajów"]}),
    "ternopil": ("Q156743", "Location", {"uk": ["Тернопіль"], "ru": ["Тернополь"], "en": ["Ternopil"], "it": ["Ternopil"], "pl": ["Tarnopol"]}),
    "warsaw": ("Q270", "Location", {"uk": ["Варшава"], "ru": ["Варшава"], "en": ["Warsaw"], "it": ["Varsavia"], "pl": ["Warszawa"]}),
    "krakow": ("Q31487", "Location", {"uk": ["Краків"], "ru": ["Краков"], "en": ["Krakow", "Kraków"], "it": ["Cracovia"], "pl": ["Kraków"]}),
    "rome": ("Q220", "Location", {"uk": ["Рим"], "ru": ["Рим"], "en": ["Rome"], "it": ["Roma"], "pl": ["Rzym"]}),
    "milan": ("Q490", "Location", {"uk": ["Мілан"], "ru": ["Милан"], "en": ["Milan"], "it": ["Milano"], "pl": ["Mediolan"]}),
    "brussels": ("Q239", "Location", {"uk": ["Брюссель"], "ru": ["Брюссель"], "en": ["Brussels"], "it": ["Bruxelles"], "pl": ["Bruksela"]}),
    "geneva": ("Q71", "Location", {"uk": ["Женева"], "ru": ["Женева"], "en": ["Geneva"], "it": ["Ginevra"], "pl": ["Genewa"]}),
    "black_sea": ("Q166", "Location", {"uk": ["Чорне море"], "ru": ["Чёрное море"], "en": ["Black Sea"], "it": ["mar Nero"], "pl": ["Morze Czarne"]}),
    "danube": ("Q1653", "Location", {"uk": ["Дунай"], "ru": ["Дунай"], "en": ["Danube"], "it": ["Danubio"], "pl": ["Dunaj"]}),
    "gdansk": ("Q1792", "Location", {"uk": ["Гданськ"], "ru": ["Гданьск"], "en": ["Gdansk", "Gdańsk"], "it": ["Danzica"], "pl": ["Gdańsk"]}),
    "venice": ("Q641", "Location", {"uk": ["Венеція"], "ru": ["Венеция"], "en": ["Venice"], "it": ["Venezia"], "pl": ["Wenecja"]}),
    "nato": ("Q7184", "Org", {"uk": ["НАТО"], "ru": ["НАТО"], "en": ["NATO"], "it": ["NATO"], "pl": ["NATO"]}),
    "eu": ("Q458", "Org", {"uk": ["ЄС", "Європейський Союз"], "ru": ["ЕС", "Евросоюз"], "en": ["EU", "European Union"], "it": ["UE", "Unione europea"], "pl": ["UE", "Unia Europejska"]}),
    "un": ("Q1065", "Org", {"uk": ["ООН"], "ru": ["ООН"], "en": ["UN", "United Nations"], "it": ["ONU", "Nazioni Unite"], "pl": ["ONZ"]}),
    "who": ("Q7817", "Org", {"uk": ["ВООЗ"], "ru": ["ВОЗ"], "en": ["WHO", "World Health Organization"], "it": ["OMS"], "pl": ["WHO", "Światowa Organizacja Zdrowia"]}),
    "unesco": ("Q7809", "Org", {"uk": ["ЮНЕСКО"], "ru": ["ЮНЕСКО"], "en": ["UNESCO"], "it": ["UNESCO"], "pl": ["UNESCO"]}),
    "wfp": ("Q204344", "Org", {"uk": ["Всесвітня продовольча програма"], "ru": ["Всемирная продовольственная программа"], "en": ["WFP", "World Food Programme"], "it": ["PAM", "Programma Alimentare Mondiale"], "pl": ["Światowy Program Żywnościowy"]}),
    "icrc": ("Q5987345", "Org", {"uk": ["МКЧХ"], "ru": ["МККК"], "en": ["ICRC"], "it": ["CICR"], "pl": ["MKCK"]}),
    "osce": ("Q81299", "Org", {"uk": ["ОБСЄ"], "ru": ["ОБСЕ"], "en": ["OSCE"], "it": ["OSCE"], "pl": ["OBWE"]}),
    "ec": ("Q8880", "Org", {"uk": ["Єврокомісія", "Європейська комісія"], "ru": ["Еврокомиссия"], "en": ["European Commission"], "it": ["Commissione europea"], "pl": ["Komisja Europejska"]}),
    "ebrd": ("Q488981", "Org", {"uk": ["ЄБРР"], "ru": ["ЕБРР"], "en": ["EBRD"], "it": ["BERS"], "pl": ["EBOR"]}),
    "iaea": ("Q41984", "Org", {"uk": ["МАГАТЕ"], "ru": ["МАГАТЭ"], "en": ["IAEA"], "it": ["AIEA"], "pl": ["MAEA"]}),
    "uz": ("Q923337", "Org", {"uk": ["Укрзалізниця"], "ru": ["Укрзализныця"], "en": ["Ukrzaliznytsia", "Ukrainian Railways"], "it": ["Ukrzaliznytsia"], "pl": ["Ukrzaliznycia"]}),
    "naftogaz": ("Q728513", "Org", {"uk": ["Нафтогаз"], "ru": ["Нафтогаз"], "en": ["Naftogaz"], "it": ["Naftogaz"], "pl": ["Naftohaz"]}),
    "ukrenergo": ("Q12132842", "Org", {"uk": ["Укренерго"], "ru": ["Укрэнерго"], "en": ["Ukrenergo"], "it": ["Ukrenergo"], "pl": ["Ukrenergo"]}),
    "worldbank": ("Q7164", "Org", {"uk": ["Світовий банк"], "ru": ["Всемирный банк"], "en": ["World Bank"], "it": ["Banca Mondiale"], "pl": ["Bank Światowy"]}),
    "eib": ("Q192247", "Org", {"uk": ["ЄІБ"], "ru": ["ЕИБ"], "en": ["EIB"], "it": ["BEI"], "pl": ["EBI"]}),
    "unicef": ("Q740308", "Org", {"uk": ["ЮНІСЕФ"], "ru": ["ЮНИСЕФ"], "en": ["UNICEF"], "it": ["UNICEF"], "pl": ["UNICEF"]}),
    "imf": ("Q7804", "Org", {"uk": ["МВФ"], "ru": ["МВФ"], "en": ["IMF"], "it": ["FMI"], "pl": ["MFW"]}),
    "znpp": ("Q909477", "Org", {"uk": ["Запорізька АЕС", "ЗАЕС"], "ru": ["Запорожская АЭС", "ЗАЭС"], "en": ["Zaporizhzhia Nuclear Power Plant", "ZNPP"], "it": ["centrale nucleare di Zaporizhzhia"], "pl": ["Zaporoska Elektrownia Atomowa"]}),
    "grain_deal": ("Q113295397", "Event", {"uk": ["Чорноморська зернова ініціатива"], "ru": ["Черноморская зерновая инициатива"], "en": ["Black Sea Grain Initiative"], "it": ["Black Sea Grain Initiative"], "pl": ["Czarnomorska Inicjatywa Zbożowa"]}),
    "chernobyl": ("Q486", "Event", {"uk": ["Чорнобильська катастрофа"], "ru": ["Чернобыльская авария"], "en": ["Chernobyl disaster"], "it": ["disastro di Chernobyl"], "pl": ["katastrofa w Czarnobylu"]}),
    "kakhovka": ("Q119123254", "Event", {"uk": ["підрив Каховської ГЕС"], "ru": ["разрушение Каховской ГЭС"], "en": ["destruction of the Kakhovka Dam"], "it": ["distruzione della diga di Kakhovka"], "pl": ["wysadzenie tamy w Nowej Kachowce"]}),
    "euro2012": ("Q22669", "Event", {"uk": ["Євро-2012"], "ru": ["Евро-2012"], "en": ["Euro 2012"], "it": ["Euro 2012"], "pl": ["Euro 2012"]}),
    "eurovision2017": ("Q23055386", "Event", {"uk": ["Євробачення-2017"], "ru": ["Евровидение-2017"], "en": ["Eurovision 2017"], "it": ["Eurovision 2017"], "pl": ["Eurowizja 2017"]}),
}

# Locative: (preposition, form) per language; English and Italian keep the nominative.
LOCATIVE: dict[str, dict[str, tuple[str, str]]] = {
    "kyiv": {"uk": ("у", "Києві"), "ru": ("в", "Киеве"), "pl": ("w", "Kijowie")},
    "lviv": {"uk": ("у", "Львові"), "ru": ("во", "Львове"), "pl": ("we", "Lwowie")},
    "kharkiv": {"uk": ("у", "Харкові"), "ru": ("в", "Харькове"), "pl": ("w", "Charkowie")},
    "odesa": {"uk": ("в", "Одесі"), "ru": ("в", "Одессе"), "pl": ("w", "Odessie")},
    "dnipro": {"uk": ("у", "Дніпрі"), "ru": ("в", "Днепре"), "pl": ("w", "Dnieprze")},
    "zaporizhzhia": {"uk": ("у", "Запоріжжі"), "ru": ("в", "Запорожье"), "pl": ("w", "Zaporożu")},
    "mykolaiv": {"uk": ("у", "Миколаєві"), "ru": ("в", "Николаеве"), "pl": ("w", "Mikołajowie")},
    "ternopil": {"uk": ("у", "Тернополі"), "ru": ("в", "Тернополе"), "pl": ("w", "Tarnopolu")},
    "warsaw": {"uk": ("у", "Варшаві"), "ru": ("в", "Варшаве"), "pl": ("w", "Warszawie")},
    "krakow": {"uk": ("у", "Кракові"), "ru": ("в", "Кракове"), "pl": ("w", "Krakowie")},
    "rome": {"uk": ("у", "Римі"), "ru": ("в", "Риме"), "pl": ("w", "Rzymie")},
    "milan": {"uk": ("у", "Мілані"), "ru": ("в", "Милане"), "pl": ("w", "Mediolanie")},
    "brussels": {"uk": ("у", "Брюсселі"), "ru": ("в", "Брюсселе"), "pl": ("w", "Brukseli")},
    "geneva": {"uk": ("у", "Женеві"), "ru": ("в", "Женеве"), "pl": ("w", "Genewie")},
    "black_sea": {"uk": ("у", "Чорному морі"), "ru": ("в", "Чёрном море"), "pl": ("na", "Morzu Czarnym")},
    "danube": {"uk": ("на", "Дунаї"), "ru": ("на", "Дунае"), "pl": ("na", "Dunaju")},
    "gdansk": {"uk": ("у", "Гданську"), "ru": ("в", "Гданьске"), "pl": ("w", "Gdańsku")},
    "venice": {"uk": ("у", "Венеції"), "ru": ("в", "Венеции"), "pl": ("w", "Wenecji")},
}
PREP_EN = {"black_sea": "in the", "danube": "on the"}
PREP_IT = {"black_sea": "nel", "danube": "sul", "warsaw": "a", "venice": "a"}

# Invented organisations (no Wikidata item): brand names, some with Cyrillic spellings.
NIL_ORGS: dict[str, dict[str, list[str]]] = {
    "vartova": {"uk": ["Vartova Data Lab", "Вартова Дата Лаб"], "ru": ["Vartova Data Lab"], "en": ["Vartova Data Lab"], "it": ["Vartova Data Lab"], "pl": ["Vartova Data Lab"]},
    "polissia": {"uk": ["Polissia Relief Network"], "ru": ["Polissia Relief Network", "Полесье Рилиф Нетворк"], "en": ["Polissia Relief Network"], "it": ["Polissia Relief Network"], "pl": ["Polissia Relief Network", "Sieć Pomocy Polesie"]},
    "karpaty": {"uk": ["Karpaty Grain Watch", "Карпати Грейн Вотч"], "ru": ["Karpaty Grain Watch"], "en": ["Karpaty Grain Watch"], "it": ["Karpaty Grain Watch"], "pl": ["Karpaty Grain Watch"]},
    "stepova": {"uk": ["Stepova Energy Coop", "Степова Енерджі Кооп"], "ru": ["Stepova Energy Coop", "Степовая Энерджи Кооп"], "en": ["Stepova Energy Coop"], "it": ["Stepova Energy Coop"], "pl": ["Stepova Energy Coop"]},
}

# Fictional people: Ukrainian first name -> (Russian, Polish) spellings; surnames are spelled by rule.
FIRST_NAMES: dict[str, tuple[str, str]] = {
    "Олена": ("Елена", "Ołena"), "Олександр": ("Александр", "Ołeksandr"), "Ігор": ("Игорь", "Ihor"),
    "Наталія": ("Наталья", "Natalija"), "Андрій": ("Андрей", "Andrij"), "Ірина": ("Ирина", "Iryna"),
    "Дмитро": ("Дмитрий", "Dmytro"), "Оксана": ("Оксана", "Oksana"), "Тарас": ("Тарас", "Taras"),
    "Юлія": ("Юлия", "Julija"), "Сергій": ("Сергей", "Serhij"), "Марія": ("Мария", "Marija"),
    "Богдан": ("Богдан", "Bohdan"), "Софія": ("София", "Sofija"), "Віктор": ("Виктор", "Wiktor"),
    "Галина": ("Галина", "Hałyna"),
}
SURNAMES: list[str] = [
    "Ткачук", "Мельничук", "Гнатюк", "Яремчук", "Савчин", "Остапенко", "Дорошук", "Кравців", "Левчишин",
    "Задорожна", "Бойчук", "Литвинчук", "Опанасюк", "Шевчишин", "Гаврилюк", "Пилипчак", "Головачук",
    "Стефанишин", "Мазурик", "Ковальчишин",
]
