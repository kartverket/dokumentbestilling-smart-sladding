---
name: testdata
description: Testdata for team Eiet i testmiljøene (grunnboken-syntest, panteboken-test, matrikkelen prodtest, Folkeregisteret dev, Brreg PPE, Altinn tt02, ID-porten test). Bruk når du trenger en testperson, en organisasjon, en eiendom av en bestemt type, en borettslagsandel eller et skjermet dokument, når du skriver eller kjører tester, eller når du skal legge til nye testdata.
---

# Testdata for team Eiet

**Alle data står i `oversikt.md` i samme mappe. Les den først.**

Originalen ligger i eiet-ki. Endre den der, ikke kopiene i teamrepoene.

Denne filen sier hvordan du finner riktig testdata, og hvordan du legger til mer.

[Confluence-siden for testdata](https://kartverket.atlassian.net/wiki/x/BIDBu) er en kopi av `oversikt.md` for de som ikke har tilgang til GitHub. Lenk gjerne til den i tekst som andre skal lese, men hent aldri data derfra. Den kan være utdatert.

<!-- TODO: lenk til oversikten til Digibok over grunnboken-syntest. -->

## Finne riktig testdata

1. Let i `oversikt.md`. Tabellene er delt etter hva du skal teste: innlogging, bestilling på vegne av andre, mottaker (person eller organisasjon), eiendomstype, testgrunnboken, borettslagsandeler og skjermede dokumenter.
2. Skriver du en test, bruk verdiene i testdatafilen i apprepoet: `e2e/tests/data/examples.ts` i se-eiendom og `apps/e2e/tests/data/examples.ts` i dokumentbestilling. `oversikt.md` forklarer hva tallene betyr.
3. Finnes ikke det du trenger, slå opp i kildene under. Finner du noe som passer, legg det til (se «Legge til testdata»).

Regler:

* Kundenumrene i `examples.ts` i se-eiendom er mocker.
* E2E-testene for Dokumentoppslag bruker bare den mockede brukeren `e2e-forer`.
* Repoet `statisk-syntetisk-enhetsregister` er arkivert, og to av organisasjonene i det finnes ikke lenger i Brreg PPE. Bruk organisasjonene i `oversikt.md`.

### Miljøer

| Hva | Adresse |
| --- | --- |
| Se eiendom | Dataene gjelder i alle testmiljøene: `seeiendom-dev`, `seeiendom-test` og `seeiendom-e2e` på `atkv3-dev.kartverket-intern.cloud` |
| Innlogging | ID-porten test, `login.test.idporten.no`, TestID |
| Altinn-innboks (tt02) | `https://info.tt02.altinn.no/no/` |
| Grunnbok | `syntest.grunnbok.no` |
| Pantebok | panteboken-test. `dokumentbestilling-dev` bruker panteboken-test. |
| Matrikkel | `prodtest.matrikkel.no`. En kopi av produksjon, ikke syntetisk. |
| Egenregistrering | `egenreg-stage.kartverket-intern.cloud` («Se mine eiendommer») |

### Personer (Folkeregisteret)

`PersonResponse.getGjeldendePostadresse()` i se-eiendom velger adresse i denne rekkefølgen: postadresse (vegadresse, så postboks), `postadresseIUtlandet` (`utenlandskAdresse`, så fritt format), bostedsadresse (vegadresse, så matrikkeladresse) og til slutt oppholdsadresse. Utenlandske adresser får postnummer `0000` og tomt poststed.

Svaret fra Folkeregisteret for alle testpersonene ligger i se-eiendom, i `backend/src/test/resources/freg/<fnr>.json`. Filene er kopiert fra `kildedata` i Tenor («Alle detaljer») 2026-12-02. Der ligger også `handmade-*.json` for adressetyper som ikke finnes i Tenor. `FregFixtureTest` viser hvilket navn og hvilken postadresse appen gir for hver fil.

Tenor viser adresser med gradering `klientadresse`, men Folkeregisteret i dev sender dem ikke til oss. Derfor gir `07894899497` og `13829397840` en annen adresse i dev enn i testen.

### Organisasjoner (Enhetsregisteret, Brreg PPE)

Frontend i se-eiendom henter adressen i `frontend/src/api/useOrgnrSearch.tsx`. Den bruker `postadresse`, ellers `forretningsadresse`. Den sjekker `konkurs` og `respons_klasse === "SlettetEnhet"`. Et konkursbo (KBO) har `konkurs: false`.

Slå opp uten innlogging:

* `https://data.ppe.brreg.no/enhetsregisteret/api/enheter/{orgnr}`
* `https://data.ppe.brreg.no/enhetsregisteret/api/underenheter/{orgnr}`

Søk etter flere med `&size=20`, for eksempel `enheter?konkurs=true` eller `enheter?underAvvikling=true`.

### Representasjoner i Altinn

Organisasjonene til testpersonene er hentet fra `/api/altinn/representasjoner` etter innlogging. Organisasjonen for bestilling på vegne av andre er satt som `bestillPaaVegneOrganizationNumber` i `application-dev-local.yml` i se-eiendom. Rollene er KONT (Utgått Fell) og DAGL (Grønn Bensin).

### Eiendommer

Caddy i se-eiendom blokkerer skript mot `/api/*` (User-Agent-filter i `frontend/build-config/caddy/Caddyfile`). Ikke skann API-et. Finn kandidater i den åpne teig-WFS-en til Geonorge, og sjekk noen få i appen i nettleseren.

`https://wfs.geonorge.no/skwms1/wfs.matrikkelen-eiendomskart-teig`, WFS 2.0.0, navnerom `app` = `http://skjema.geonorge.no/SOSI/produktspesifikasjon/Matrikkelen-Eiendomskart-Teig/20211101`.

* `typeNames=app:Anleggsprojeksjonsflate`: anleggseiendommer, med `anleggstype`
* `typeNames=app:Teig` med et `fes:Filter` der feltet er `true`: `tvist`, `teigMedFlereMatrikkelenheter`, `uregistrertJordsameie` eller `matrikkelenhet/app:Matrikkelenhet/app:punktfeste`
* Bruk `count=10`. Svaret har `kommunenummer` og `matrikkelnummerTekst`.

WFS-en viser produksjon i dag, og matrikkelen i test kan være en eldre kopi. Sjekk derfor alltid treffet i appen i dev.

`/api/basicinfo/{kommune}/{gnr}/{bnr}` krever ikke innlogging. Feste- og seksjonsnummer sendes som query-parametere, ikke i stien:

```
/api/basicinfo/0301/46/115?festenummer=0&seksjonsnummer=84
```

`/api/grunnbok/borettslag/{kommune}/{gnr}/{bnr}` viser borettslag og andeler. `/api/bestill/borettslagsandel/{orgnr}/{andelsnummer}` krever innlogging.

Kode som `oversikt.md` beskriver med vanlige ord:

* Søk på én av flere adresser: `soktAdresse`
* Seksjon uten egen teig: `isSeksjonWithoutTeig`
* Borettslag som mangler i grunnboken-syntest: `borettslag: false`

### Skjermede dokumenter i dokumentbestilling

Kilden er `apps/e2e/tests/data/examples.ts` i dokumentbestilling (puljene `SKJERMET_*`, `HAR_BLITT_SKJERMET_*` og `HAR_BLITT_AVSKJERMET_*`, hentet med `claimNext`). Bestillingene seedes i `db/migration-test`, blant annet `V49_2__seed_bestillinger_skjermet_pool.sql`. En ny bestilling spør Pantebok om graderingen, så dokumentet må også være gradert i panteboken-test. Ellers avskjermer API-et det. Se eiendom og dokumentbestilling bruker samme panteboken-test i alle miljøer, så graderingen er lik overalt. Bestillingene og statusene i puljene finnes bare i e2e-databasen. Testerne bruker dev og test, der bestillingene er andre. `oversikt.md` lister derfor bare dokumentene, ikke puljene. Graderingen til hvert dokument i Pantebok står i opptaket `apps/e2e/eksterne-mock/opptak/pantebok.json` (feltet `tilgang`). Opptaket fra 2026-11-03 viser at `2012/427/200` er fortrolig, selv om kommentaren i `examples.ts` sier at den er ugradert.

## Legge til testdata

1. Finn kandidaten i kilden:

   | Hva | Hvor |
   | --- | --- |
   | Person | Tenor (`testdata.skatteetaten.no`). Se `README.md` i `backend/src/test/resources/freg/` i se-eiendom for søk (KQL) og et skript for nettleserkonsollen. Tenor er bare til lesing og kan ikke filtrere på adressetype. Personer med adressetyper som ikke finnes i Tenor, må lages i et annet verktøy, for eksempel Dolly. |
   | Organisasjon | Brreg PPE, se «Organisasjoner» over |
   | Eiendom | Teig-WFS-en til Geonorge, se «Eiendommer» over |
   | Data i grunnboken | Må lages i grunnboken-syntest. Lag dem i 3310 Hole, med eiere som har fødselsnummer som starter med `1392`. |
   | Skjermet dokument | Dokumentet må være gradert i panteboken-test |

2. Sjekk i appen i dev at dataene gir det du skal teste.
3. Legg dataene i riktig tabell i `oversikt.md`. Bare dataene, med en kort merknad. Ikke skriv feil, hva appen viser, eller annet som fort blir utdatert. Skriv uten API-er, filnavn, feltnavn og kode. Oppdater datoen øverst i filen.
4. Ny person: legg svaret fra Folkeregisteret i `backend/src/test/resources/freg/` i se-eiendom, og en sak i `FregFixtureTest`.
5. Skal en test bruke dataene, legg dem i `e2e/tests/data/examples.ts` i se-eiendom eller `apps/e2e/tests/data/examples.ts` i dokumentbestilling.
6. Teknisk forklaring på et oppslag skrives i denne filen, ikke i `oversikt.md`.

Steg 3 og 6 endrer skillen i eiet-ki. Steg 4 og 5 endrer apprepoet som eier filene, i en egen PR der. I Copilot CLI (cplt) kan agenten bare lese de andre repoene, så åpne apprepoet og gjør endringen der.

Finner du en feil i appen mens du leter, lag en Jira-sak. Ikke skriv den i skillen.

### Etter endringen

* Endre skill-filene i eiet-ki, ikke kopiene i teamrepoene. Kjør `./sync-repo-files.sh` etter merge.
* `oversikt.md` er fasiten. Confluence-siden for testdata er en kopi for de som ikke har tilgang til GitHub. Etter merge limer noen inn `oversikt.md` i Confluence med Sett inn → Markup → Markdown. Behold innholdsfortegnelsen øverst på siden, og bytt bare innholdet under den.
