zonas_unicas = np.unique(zonas)
generador = np.random.default_rng(semilla)
zonas_aleatorias = generador.permutation(zonas_unicas)
# ...
for zonas_validacion in np.array_split(zonas_aleatorias, cantidad):
    mascara_validacion = np.isin(zonas, zonas_validacion)
    train = indices[~mascara_validacion]
    validacion = indices[mascara_validacion]