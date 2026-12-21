"""Test de integración: persistencia real del agente con SqliteSaver entre instancias."""

import sqlite3

from langgraph.checkpoint.sqlite import SqliteSaver

from asesor_alquileres.application.use_cases.agendar_visita import AgendarVisita
from asesor_alquileres.application.use_cases.agent.grafo import crear_grafo
from asesor_alquileres.application.use_cases.calcular_costo_alquiler import CalcularCostoAlquiler
from asesor_alquileres.application.use_cases.resolver_aprobacion import ResolverAprobacion
from asesor_alquileres.application.use_cases.responder_consulta import ResponderConsulta
from asesor_alquileres.application.use_cases.verificar_clausula import VerificarClausula
from tests.fakes import FakeLLM, FakeRepository, FakeRetriever


def _crear_grafo(ruta_checkpoints, llm, retriever, repo):
    conexion = sqlite3.connect(str(ruta_checkpoints), check_same_thread=False)
    saver = SqliteSaver(conexion)
    saver.setup()
    use_cases = {
        "responder_consulta": ResponderConsulta(llm=llm, retriever=retriever),
        "calcular_costo": CalcularCostoAlquiler(repository=repo),
        "verificar_clausula": VerificarClausula(
            repository=repo, retriever=retriever, llm=llm
        ),
        "agendar_visita": AgendarVisita(repository=repo, approval=repo),
        "resolver_aprobacion": ResolverAprobacion(repository=repo, approval=repo),
    }
    grafo = crear_grafo(use_cases, llm, retriever, repo, checkpointer=saver)
    return grafo, conexion


def test_sqlite_saver_persiste_estado_entre_instancias(tmp_path):
    ruta = tmp_path / "checkpoints.db"
    llm = FakeLLM(
        respuestas=['{"intencion": "calcular_costo", "parametros": {"inmueble_id": "inmueble_001"}}']
    )
    retriever = FakeRetriever()
    repo = FakeRepository()

    grafo1, conexion1 = _crear_grafo(ruta, llm, retriever, repo)
    try:
        resultado = grafo1.invoke(
            {
                "consulta_original": "costo inmueble_001",
                "parametros": {},
                "contexto_rag": [],
                "citas": [],
                "herramienta_a_ejecutar": None,
                "requiere_aprobacion": False,
                "id_aprobacion_pendiente": None,
                "respuesta_final": None,
            },
            config={"configurable": {"thread_id": "sesion_persistente"}},
        )
        assert "340,000.00" in resultado["respuesta_final"]
    finally:
        conexion1.close()

    # Nueva instancia (simula reinicio del proceso) sobre el mismo archivo SQLite
    grafo2, conexion2 = _crear_grafo(ruta, llm, retriever, repo)
    try:
        estado = grafo2.get_state(
            {"configurable": {"thread_id": "sesion_persistente"}}
        )
        assert estado.values["intencion"] == "calcular_costo"
        assert estado.values["consulta_original"] == "costo inmueble_001"
        assert len(estado.values["mensajes"]) == 2
        # Otra sesión no ve el estado de la primera
        estado_otro = grafo2.get_state({"configurable": {"thread_id": "otra"}})
        assert not estado_otro.values
    finally:
        conexion2.close()
