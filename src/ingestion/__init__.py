from cenapred import ingest_cenapred
from chirps import ingest_chirps
from nasa_power import ingest_nasa_power
from openaq import ingest_openaq
from inegi import ingest_inegi
from maiac import ingest_maiac

from config.settings import FECHA_INICIO, FECHA_FIN


def ingest_all(start, end) -> None:

    # 1. INEGI: genera geometría municipal y datos complementarios
    ingest_inegi()

    # 2. CENAPRED: datos históricos de riesgos
    ingest_cenapred()

    # 3. CHIRPS: precipitación
    ingest_chirps(start, end)

    # 4. NASA POWER: variables meteorológicas
    ingest_nasa_power(start, end)

    # 5. OpenAQ: calidad del aire
    ingest_openaq(start, end)

    # 6. MAIAC: aerosoles atmosféricos
    ingest_maiac(start, end)


if __name__ == "__main__":
    ingest_all(FECHA_INICIO, FECHA_FIN)