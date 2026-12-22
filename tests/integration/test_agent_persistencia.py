"""Test de integración: persistencia real del agente con SqliteSaver entre instancias."""

import sqlite3

from langgraph.checkpoint.sqlite import SqliteSaver

from asesor_alquileres.application.use_cases.agendar_visita import AgendarVisita
from asesor_alquileres.application.use_cases.agent.grafo import crear_grafo
from asesor_alquileres.application.use_cases.calcular_costo_alquiler import (
    CalcularCostoAlquiler,
)
from asesor_alquileres.application.use_cases.contenedor import CasosDeUso
from asesor_alquileres.application.use_cases.resolver_aprobacion import (
    ResolverAprobacion,
)
from asesor_alquileres.application.use_cases.responder_consulta import (
    ResponderConsulta,
)
from asesor_alquileres.application.use_cases.verificar_clausula import (
    VerificarClausula,
)


def _crear_grafo(ruta_checkpoints, llm, retriever, repo, tracer):
    conexion = sqlite3.connect(str(ruta_checkpoints), check_same_thread=False)
    saver = SqliteSaver(conexion)
    saver.setup()
    use_cases = CasosDeUso(
        responder_consulta=ResponderConsulta(
            llm=llm, retriever=retriever, tracer=tracer
        ),
        calcular_costo=CalcularCostoAlquiler(repository=repo, tracer=tracer),
        verificar_clausula=VerificarClausula(
            repository=repo, retriever=retriever, llm=llm, tracer=tracer
        ),
        agendar_visita=AgendarVisita(
            repository=repo, approval=repo, tracer=tracer
        ),
        resolver_aprobacion=ResolverAprobacion(
            repository=repo, approval=repo, tracer=tracer
        ),
    )
    grafo = crear_grafo(
        use_cases, llm, retriever, checkpointer=saver, tracer=tracer
    )
    return grafo, conexion


def test_sqlite_saver_persiste_estado_entre_instancias(
    tmp_path, llm, retriever, repo, tracer
):
    ruta = tmp_path / "checkpoints.db"
    llm.respuestas = [
        (
            '{"intencion": "calcular_costo", '
            '"parametros": {"inmueble_id": "inmueble_001"}}'
        )
    ]

    grafo1, conexion1 = _crear_grafo(ruta, llm, retriever, repo, tracer)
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
    grafo2, conexion2 = _crear_grafo(ruta, llm, retriever, repo, tracer)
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
