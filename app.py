import streamlit as st
import pandas as pd
import joblib
import os
import ast

# Configuración visual de la página
st.set_page_config(page_title="Recomendador Híbrido", layout="centered")
st.title("🎬 Sistema Híbrido de Recomendación de Películas")

# ==========================================
# 1. CARGA DE MODELOS (CEREBRO)
# ==========================================
# Usamos @st.cache_resource para que no cargue los archivos pesados cada vez que das un clic
@st.cache_resource
def cargar_modelos():
    all_df = pd.read_csv('Data/all_df_procesado.csv')
    q_movies = pd.read_csv('Data/q_movies_procesado.csv')

    matriz_tfidf = joblib.load('Data/matriz_tfidf.pkl')
    motor_contenido = joblib.load('Data/motor_contenido.pkl')
    motor_colaborativo = joblib.load('Data/motor_colaborativo.pkl')
    movie_user_mat = joblib.load('Data/movie_user_mat.pkl')

    indices = joblib.load('Data/indices.pkl')
    indices_matriz = joblib.load('Data/indices_matriz.pkl')
    indices_movie = joblib.load('Data/indices_movie.pkl')

    return all_df, q_movies, matriz_tfidf, motor_contenido, motor_colaborativo, movie_user_mat, indices, indices_matriz, indices_movie

# Cargamos todo a la memoria
all_df, q_movies, matriz_tfidf, motor_contenido, motor_colaborativo, movie_user_mat, indices, indices_matriz, indices_movie = cargar_modelos()


# ==========================================
# 2.LÓGICA DE BACK-END 
# ==========================================
def recomendacion_cold_start(n_recomendaciones=5):
    st.info("¡Usuario nuevo o película no encontrada! Recomendando éxitos seguros (Cold-Start):")
    return q_movies[['title', 'release_year', 'score']].head(n_recomendaciones)

def recomendar_hibrido_final(titulo_pelicula, n_recomendaciones=5):
    titulo_buscado = titulo_pelicula.lower()

    if titulo_buscado not in indices:
        return recomendacion_cold_start(n_recomendaciones)

    idx_contenido = indices[titulo_buscado]
    if isinstance(idx_contenido, pd.Series):
        idx_contenido = idx_contenido.iloc[0]
    id_real_pelicula = all_df.loc[idx_contenido, 'id']

    recomendaciones = {}

    # --- FASE A: Contenido ---
    vector_pelicula = matriz_tfidf[idx_contenido]
    _, indices_vecinos_cont = motor_contenido.kneighbors(vector_pelicula, n_neighbors=16)

    puntaje = 15
    for i in indices_vecinos_cont[0][1:]:
        id_peli = all_df.loc[i, 'id']
        recomendaciones[id_peli] = puntaje
        puntaje -= 1

    # --- FASE B: Colaborativo ---
    if id_real_pelicula in indices_matriz:
        idx_colab = indices_matriz[id_real_pelicula]
        _, indices_vecinos_colab = motor_colaborativo.kneighbors(
            movie_user_mat.iloc[idx_colab, :].values.reshape(1, -1)
        )

        puntaje_colab = 15
        for i in indices_vecinos_colab[0][1:]:
            id_peli = indices_movie[i]
            if id_peli in recomendaciones:
                recomendaciones[id_peli] += (puntaje_colab * 1.5)
            else:
                recomendaciones[id_peli] = puntaje_colab
            puntaje_colab -= 1

    # --- FASE C: FUSIÓN ---
    if not recomendaciones:
        return recomendacion_cold_start(n_recomendaciones)

    df_hibrido = pd.DataFrame(list(recomendaciones.items()), columns=['id', 'hybrid_score'])
    df_hibrido = df_hibrido.merge(all_df[['id', 'title', 'release_year', 'score']], on='id', how='left')
    df_hibrido = df_hibrido.sort_values(by=['hybrid_score', 'score'], ascending=[False, False])

    return df_hibrido[['title', 'release_year', 'hybrid_score']].head(n_recomendaciones)


# ==========================================
# 3. INTERFAZ WEB (FRONT-END)
# ==========================================
# Controlamos en qué paso de la demo estamos
if "step" not in st.session_state:
    st.session_state.step = 1

# --- PASO 1: PERFIL DEL USUARIO ---
if st.session_state.step == 1:
    st.header("Paso 1: Creación de Perfil")

    nombre = st.text_input("Por favor, ingresa tu nombre:")
    edad = st.text_input("Ingresa tu edad:")
    genero = st.selectbox("Ingresa tu género:", ["M", "F", "Otro"])

    if st.button("Siguiente"):
        if nombre and edad:
            st.session_state.nombre = nombre
            st.session_state.edad = edad
            st.session_state.genero = genero
            st.session_state.step = 2
            st.rerun() # Actualiza la página
        else:
            st.warning("Debes ingresar tu nombre y edad para continuar.")

# --- PASO 2: BÚSQUEDA ---
elif st.session_state.step == 2:
    st.header(f"¡Hola {st.session_state.nombre}!")
    st.write("Para conocer tus gustos, busca una película que te encante.")

    busqueda = st.text_input("Escribe parte del título (en inglés, ej. 'Matrix'):")

    # Mantenemos esta buena idea de tu compañero: sugerir películas si el usuario no sabe el nombre exacto
    if st.button("Buscar"):
        resultados = all_df[all_df['title'].str.contains(busqueda, case=False, na=False)]
        st.session_state.resultados_busqueda = resultados[['title', 'release_year']].head(10)
        # Guardamos la palabra exacta que escribió por si no hay resultados
        st.session_state.busqueda_actual = busqueda

    if "resultados_busqueda" in st.session_state:
        # CASO A: ¡Sí encontramos películas!
        if not st.session_state.resultados_busqueda.empty:
            opciones = st.session_state.resultados_busqueda.apply(
                lambda x: f"{x['title']} ({x['release_year']})", axis=1
            ).tolist()

            # 2. Agregamos tu nueva opción al final de la lista
            opcion_cold_start = "❌ Mi película no está en la lista"
            opciones.append(opcion_cold_start)

            seleccion = st.selectbox("Selecciona tu película exacta:", opciones)
            
            if st.button("Confirmar Película"):
                if seleccion == opcion_cold_start:
                    # Mandamos el texto de búsqueda original para forzar el Cold-Start en el backend
                    st.session_state.pelicula = st.session_state.busqueda_actual
                else:
                    titulo_exacto = seleccion.split(" (")[0]
                    st.session_state.pelicula = titulo_exacto

                st.session_state.step = 3
                st.rerun()
                
        # CASO B: La búsqueda no arrojó resultados (¡AQUÍ ACTIVAMOS EL COLD-START!)
        else:
            st.warning("No encontramos ninguna película con ese nombre exacto en nuestra base de datos. 🕵️‍♂️")
            st.info("¡Pero no te preocupes! Podemos darte recomendaciones generales con los mayores éxitos del cine.")
            
            if st.button("Ver recomendaciones generales (Cold-Start)"):
                # Pasamos la palabra inventada/desconocida al sistema
                st.session_state.pelicula = st.session_state.busqueda_actual
                st.session_state.step = 3
                st.rerun()


# --- PASO 3: RECOMENDACIONES ---
elif st.session_state.step == 3:
    st.header("Paso 3: Tus Recomendaciones Híbridas")
    st.write(f"Película base: **{st.session_state.pelicula}**")
    
    with st.spinner('⏳ Analizando el multiverso del cine...'):
        df_resultados = recomendar_hibrido_final(st.session_state.pelicula)
    
    st.dataframe(df_resultados)

    if st.button("Pasar a la Evaluación"):
        st.session_state.step = 4
        st.rerun()

# --- PASO 4: FEEDBACK (CORREGIDO DE BUGS) ---
elif st.session_state.step == 4:
    st.header("Paso 4: Tu Opinión es Importante")

    # 1. Creamos el "candado" en la memoria si no existe
    if "feedback_guardado" not in st.session_state:
        st.session_state.feedback_guardado = False

    # 2. Si el feedback AÚN NO se ha guardado, mostramos el formulario y el botón de guardar
    if not st.session_state.feedback_guardado:
        satisfaccion = st.slider(f"{st.session_state.nombre}, del 1 al 5, ¿qué tanto te gustaron?", 1, 5)
        comentario = st.text_area("¿Algún comentario adicional? (Opcional)")

        if st.button("Guardar feedback"):
            
            # --- RESCATAMOS LA LÓGICA DE EXTRACCIÓN DE GÉNERO ---
            titulo_lower = st.session_state.pelicula.lower()
            if titulo_lower in indices:
                idx_peli = indices[titulo_lower]
                if isinstance(idx_peli, pd.Series):
                    idx_peli = idx_peli.iloc[0]

                lista_generos = all_df.loc[idx_peli, 'genres_list']

                if isinstance(lista_generos, str):
                    try:
                        lista_generos = ast.literal_eval(lista_generos)
                    except Exception:
                        lista_generos = []

                genero_principal = (
                    lista_generos[0]
                    if isinstance(lista_generos, list) and len(lista_generos) > 0
                    else 'Desconocido'
                )
            else:
                genero_principal = 'Cold-Start (Desconocido)'

            # --- RESCATAMOS TUS NOMBRES DE COLUMNAS EXACTOS ---
            data = {
                'nombre_usuario': [st.session_state.nombre],
                'edad': [st.session_state.edad],
                'genero_usuario': [st.session_state.genero],
                'pelicula_buscada': [st.session_state.pelicula],
                'genero_pelicula_buscada': [genero_principal],
                'satisfaccion_1_a_5': [satisfaccion],
                'comentario': [comentario]
            }

            df_feedback = pd.DataFrame(data)
            archivo = "feedback_estudiantes.csv"

            if not os.path.isfile(archivo):
                df_feedback.to_csv(archivo, index=False)
            else:
                df_feedback.to_csv(archivo, mode='a', header=False, index=False)

            # 3. Cerramos el candado y recargamos la página para que desaparezca el botón de guardar
            st.session_state.feedback_guardado = True
            st.rerun()

    # 4. Si el feedback YA se guardó (candado cerrado), solo mostramos el éxito y el botón de reinicio
    if st.session_state.feedback_guardado:
        st.success("✅ ¡Feedback guardado con éxito en la base de datos! Gracias por probar la Demo.")
        
        # Este botón ahora está afuera, por lo que no desaparecerá
        if st.button("Registrar otro estudiante"):
            # Borramos toda la memoria para volver al Paso 1 limpios
            for key in list(st.session_state.keys()):
                del st.session_state[key]
            st.rerun()