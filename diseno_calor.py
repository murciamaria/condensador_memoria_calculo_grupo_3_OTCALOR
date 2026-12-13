from dataclasses import dataclass
import math
from typing import Dict, Tuple


def fmt(valor: float, decimales: int = 3) -> str:
    """Formatea un número flotante usando punto para miles y coma para decimales."""
    texto = f"{valor:,.{decimales}f}"
    return texto.replace(",", "_").replace(".", ",").replace("_", ".")


# PARÁMETROS DE ENTRADA Y PROPIEDADES
# =============================================================================

@dataclass
class CondicionesOperacion:
    """Condiciones experimentales de superficie limpia (Morozyuk et al., 2023)."""
    T_ae: float = 24.6        # Temperatura entrada aire [°C]
    T_as: float = 34.6        # Temperatura salida aire [°C]
    m_a: float = 0.274        # Flujo másico de aire [kg/s]
    m_r: float = 0.015        # Flujo másico de R507A [kg/s]
    Q_c_exp: float = 2800.0   # Carga térmica experimental [W]
    dp_a_exp: float = 120.1   # Caída de presión medida lado aire [Pa]
    W_fan_exp: float = 195.0  # Potencia eléctrica medida de ventiladores [W]
    dT_lm_exp: float = 7.52   # LMTD experimental [K]
    U_o_exp: float = 31.90    # Coeficiente global experimental [W/(m²·K)]
    q_flux_exp: float = 240.1 # Flujo térmico externo experimental [W/m²]
    v_a_exp: float = 2.90     # Velocidad media experimental del aire [m/s]
    T_3_hip: float = 34.0     # Temperatura hipotética de líquido subenfriado [°C]
    T_2_est: float = 88.954   # Temperatura estimada de descarga de vapor [°C]


@dataclass
class PropiedadesAire:
    """Propiedades del aire a temperatura media (~29,6 °C)."""
    rho: float = 1.166        # Densidad [kg/m³]
    cp: float = 1006.0        # Calor específico [J/(kg·K)]
    mu: float = 1.86e-5       # Viscosidad dinámica [Pa·s]
    k: float = 0.02645        # Conductividad térmica [W/(m·K)]


@dataclass
class PropiedadesR507A:
    """Propiedades termofísicas del R507A en las tres zonas (~38,2 °C / 1,79 MPa)."""
    # Saturación (tabla Multigas) para interpolación lineal entre 38 °C y 39 °C
    T_sat_inf: float = 38.0
    h_f_inf: float = 256.64   # [kJ/kg]
    h_g_inf: float = 375.93   # [kJ/kg]
    T_sat_sup: float = 39.0
    h_f_sup: float = 258.29   # [kJ/kg]
    h_g_sup: float = 376.09   # [kJ/kg]
    h_3_34C: float = 250.15   # Líquido subenfriado a 34 °C [kJ/kg]

    # Transporte fase vapor (zona 1 - consistente con Re=74.600, Pr=1,01, h=396)
    rho_G: float = 101.1      # [kg/m³]
    mu_G: float = 1.6001e-5   # [Pa·s]
    k_G: float = 0.01899      # [W/(m·K)]
    cp_G: float = 1198.7      # [J/(kg·K)]

    # Transporte fase líquida (zonas 2-LO y 3 - consistente con Re=10.600, Pr=3,12, h=423)
    rho_L: float = 978.1      # [kg/m³]
    mu_L: float = 1.1261e-4   # [Pa·s]
    k_L: float = 0.05949      # [W/(m·K)]
    cp_L: float = 1648.4      # [J/(kg·K)]

    # Tensión superficial aproximada a 38 °C (para correlación de Friedel)
    sigma: float = 0.0046     # [N/m]


@dataclass
class PropiedadesMateriales:
    """Propiedades térmicas, mecánicas y ambientales de los materiales."""
    k_Cu: float = 385.0       # Conductividad cobre Cu-DHP [W/(m·K)]
    rho_Cu: float = 8960.0    # Densidad cobre [kg/m³]
    k_Al: float = 205.0       # Conductividad aluminio 1100/3003 [W/(m·K)]
    rho_Al: float = 2700.0    # Densidad aluminio [kg/m³]
    rho_acero: float = 7850.0 # Densidad acero galvanizado [kg/m³]
    P_diseno_MPa: float = 2.5 # Presión de diseño (25,0 bar) [MPa]
    sigma_adm_MPa: float = 41.0  # Esfuerzo admisible preliminar Cu-DHP [MPa]
    E_junta: float = 1.0      # Eficiencia de junta (tubo sin costura)
    y_temp: float = 0.4       # Coeficiente de temperatura


@dataclass
class GeometriaCondensador:
    """Parámetros geométricos de un haz de tubos aleteados."""
    nombre: str
    W_c: float                # Ancho / longitud recta de tubos [m]
    H_c: float                # Alto del núcleo [m]
    D_c: float                # Profundidad del núcleo [m]
    d_o: float                # Diámetro exterior tubo [m]
    d_i: float                # Diámetro interior tubo [m]
    N_t: int                  # Número total de tramos rectos de tubo
    N_circuitos: int          # Número de circuitos paralelos de R507A
    N_filas: int              # Número de filas atravesadas por el aire
    N_f: int                  # Número de aletas planas continuas
    S_T: float                # Paso transversal entre tubos [m]
    S_L: float                # Paso longitudinal entre tubos [m]
    S_f: float                # Paso centro a centro entre aletas [m]
    t_f: float                # Espesor de aleta [m]
    R_fi: float = 0.0         # Resistencia de ensuciamiento interna [m²·K/W]
    R_fo: float = 0.0         # Resistencia de ensuciamiento externa [m²·K/W]


# LADO REFRIGERANTE (TUBOS - R507A)
# =============================================================================

def factor_friccion_petukhov(Re: float) -> float:
    """Factor de fricción de Darcy para flujo turbulento en tubo liso (Petukhov)."""
    if Re < 2300.0:
        return 64.0 / Re
    return (0.79 * math.log(Re) - 1.64) ** (-2.0)


def multiplicador_friedel_local(
    x: float, G: float, d_i: float, prop: PropiedadesR507A
) -> float:
    """Calcula el multiplicador bifásico local phi_LO² de Friedel para una calidad x."""
    g = 9.81
    Re_LO = G * d_i / prop.mu_L
    Re_GO = G * d_i / prop.mu_G
    f_LO = factor_friccion_petukhov(Re_LO)
    f_GO = factor_friccion_petukhov(Re_GO)

    # Propiedades homogéneas para Froude y Weber
    rho_H = 1.0 / (x / prop.rho_G + (1.0 - x) / prop.rho_L)
    Fr_H = (G ** 2) / (g * d_i * (rho_H ** 2))
    We_L = (G ** 2) * d_i / (prop.sigma * rho_H)

    E = (1.0 - x) ** 2 + (x ** 2) * (prop.rho_L * f_GO) / (prop.rho_G * f_LO)
    F = (x ** 0.78) * ((1.0 - x) ** 0.224)
    H = (
        ((prop.rho_L / prop.rho_G) ** 0.91)
        * ((prop.mu_G / prop.mu_L) ** 0.19)
        * ((1.0 - prop.mu_G / prop.mu_L) ** 0.70)
    )
    return E + (3.24 * F * H) / ((Fr_H ** 0.045) * (We_L ** 0.035))


def calcular_lado_refrigerante(
    op: CondicionesOperacion,
    r507: PropiedadesR507A,
    geom: GeometriaCondensador,
) -> Dict[str, float]:
    """Ejecuta balance entálpico, Mikheev, Boyko-Kruzhilin y caída de presión interna."""
    # Temperatura de condensación deducida de LMTD experimental isotérmica
    a_lm = math.exp((op.T_as - op.T_ae) / op.dT_lm_exp)
    T_c = (a_lm * op.T_as - op.T_ae) / (a_lm - 1.0)

    # Interpolación de entalpías saturadas a T_c
    frac_T = (T_c - r507.T_sat_inf) / (r507.T_sat_sup - r507.T_sat_inf)
    h_f = r507.h_f_inf + frac_T * (r507.h_f_sup - r507.h_f_inf)
    h_g = r507.h_g_inf + frac_T * (r507.h_g_sup - r507.h_g_inf)
    h_3 = r507.h_3_34C

    dh_tot = (op.Q_c_exp / 1000.0) / op.m_r
    h_2 = h_3 + dh_tot

    # Reparto de cargas térmicas por zona [W]
    Q_1 = op.m_r * (h_2 - h_g) * 1000.0
    Q_2 = op.m_r * (h_g - h_f) * 1000.0
    Q_3 = op.m_r * (h_f - h_3) * 1000.0

    # Velocidad másica interna por circuito
    A_ti = math.pi * (geom.d_i ** 2) / 4.0
    G = (op.m_r / geom.N_circuitos) / A_ti

    # Zona 1: vapor sobrecalentado (Mikheev)
    Re_1 = G * geom.d_i / r507.mu_G
    Pr_1 = r507.cp_G * r507.mu_G / r507.k_G
    Nu_1 = 0.021 * (Re_1 ** 0.8) * (Pr_1 ** 0.43)
    h_i1 = Nu_1 * r507.k_G / geom.d_i

    # Zona 3 y referencia LO: líquido (Mikheev)
    Re_3 = G * geom.d_i / r507.mu_L
    Pr_3 = r507.cp_L * r507.mu_L / r507.k_L
    Nu_3 = 0.021 * (Re_3 ** 0.8) * (Pr_3 ** 0.43)
    h_i3 = Nu_3 * r507.k_L / geom.d_i
    h_LO = h_i3

    # Zona 2: condensación bifásica (Boyko-Kruzhilin)
    r_dens = r507.rho_L / r507.rho_G
    h_x0 = h_LO
    h_x1 = h_LO * math.sqrt(r_dens)
    h_i2_extremos = 0.5 * (h_x0 + h_x1)
    h_i2_integral = h_LO * (2.0 / (3.0 * (r_dens - 1.0))) * ((r_dens ** 1.5) - 1.0)

    # Estimación de caída de presión interna por circuito
    L_circ = (geom.N_t / geom.N_circuitos) * geom.W_c
    L_1 = L_circ * (Q_1 / op.Q_c_exp)
    L_2 = L_circ * (Q_2 / op.Q_c_exp)
    L_3 = L_circ * (Q_3 / op.Q_c_exp)

    f_1 = factor_friccion_petukhov(Re_1)
    f_3 = factor_friccion_petukhov(Re_3)
    dp_f1 = f_1 * (L_1 / geom.d_i) * (G ** 2) / (2.0 * r507.rho_G)
    dp_f3 = f_3 * (L_3 / geom.d_i) * (G ** 2) / (2.0 * r507.rho_L)

    # Integración numérica (trapecios, 50 intervalos) de Friedel en x in [0, 1]
    n_pasos = 50
    dx = 1.0 / n_pasos
    phi_prom = 0.0
    for k in range(n_pasos):
        x_mid = (k + 0.5) * dx
        phi_prom += multiplicador_friedel_local(x_mid, G, geom.d_i, r507) * dx
    dp_LO_2 = f_3 * (L_2 / geom.d_i) * (G ** 2) / (2.0 * r507.rho_L)
    dp_f2 = phi_prom * dp_LO_2

    # Aceleración (condensación completa x=1 -> x=0: signo negativo = recuperación)
    dp_acel = (G ** 2) * (1.0 / r507.rho_L - 1.0 / r507.rho_G)

    # Gravedad (flujo descendente desde colector superior al inferior, dz ≈ -H_c)
    rho_prom_tp = 0.5 * (r507.rho_L + r507.rho_G)
    dp_grav = -rho_prom_tp * 9.81 * (geom.H_c * 0.41)

    # Pérdidas locales en codos de retorno (K_codo ≈ 1,5 por curva en U)
    n_retornos = max(int(geom.N_t / geom.N_circuitos) - 1, 1)
    rho_ref_ret = 0.25 * r507.rho_L + 0.75 * r507.rho_G
    dp_ret = n_retornos * 1.5 * (G ** 2) / (2.0 * rho_ref_ret)

    dp_total_modelo = dp_f1 + dp_f2 + dp_f3 + dp_acel + dp_grav + dp_ret

    # Comprobación exacta de la tabla de caída de presión del informe (Entrega 2/3)
    dp_informe = 159.0 + 1500.0 + 20.0 - 289.0 - 633.0 + 546.0

    return {
        "T_c": T_c,
        "h_f": h_f,
        "h_g": h_g,
        "h_3": h_3,
        "h_2": h_2,
        "dh_tot": dh_tot,
        "Q_1": Q_1,
        "Q_2": Q_2,
        "Q_3": Q_3,
        "A_ti": A_ti,
        "G": G,
        "Re_1": Re_1,
        "Pr_1": Pr_1,
        "h_i1": h_i1,
        "Re_3": Re_3,
        "Pr_3": Pr_3,
        "h_i3": h_i3,
        "r_dens": r_dens,
        "h_x1": h_x1,
        "h_i2_extremos": h_i2_extremos,
        "h_i2": h_i2_integral,
        "dp_f1": dp_f1,
        "dp_f2": dp_f2,
        "dp_f3": dp_f3,
        "dp_acel": dp_acel,
        "dp_grav": dp_grav,
        "dp_ret": dp_ret,
        "dp_r_modelo": dp_total_modelo,
        "dp_r_informe": dp_informe,
    }


# LADO AIRE (ALETAS - BRIGGS-YOUNG, SCHMIDT Y ROBINSON-BRIGGS)
# =============================================================================

def calcular_lado_aire(
    op: CondicionesOperacion,
    aire: PropiedadesAire,
    mat: PropiedadesMateriales,
    geom: GeometriaCondensador,
) -> Dict[str, float]:
    """Calcula áreas, h_o (Briggs-Young), eta_o (Schmidt), dp_a y ventilación."""
    # Balance térmico del lado aire
    Q_a = op.m_a * aire.cp * (op.T_as - op.T_ae)
    error_balance_pct = abs(op.Q_c_exp - Q_a) / op.Q_c_exp * 100.0

    # Geometría del paso del aire
    delta_Cu = (geom.d_o - geom.d_i) / 2.0
    A_fr = geom.W_c * geom.H_c
    A_cs = A_fr * (1.0 - geom.d_o / geom.S_T) * (1.0 - geom.t_f / geom.S_f)
    G_max = op.m_a / A_cs
    A_cs_impl = op.m_a / (aire.rho * op.v_a_exp)

    # Comprobación de cabida axial y áreas superficiales
    L_ocupado = (geom.N_f - 1) * geom.S_f + geom.t_f
    A_f1 = (
        2.0 * (geom.H_c * geom.D_c - geom.N_t * math.pi * (geom.d_o ** 2) / 4.0)
        + 2.0 * (geom.H_c + geom.D_c) * geom.t_f
    )
    A_f = geom.N_f * A_f1
    A_b = geom.N_t * math.pi * geom.d_o * (geom.W_c - geom.N_f * geom.t_f)
    A_o = A_f + A_b
    A_i = geom.N_t * math.pi * geom.d_i * geom.W_c
    A_o_exp = op.Q_c_exp / op.q_flux_exp

    # Convección exterior: Briggs-Young
    Re_do = G_max * geom.d_o / aire.mu
    Pr_a = aire.cp * aire.mu / aire.k
    r_eq = 1.28 * geom.S_T * math.sqrt((geom.S_L / geom.S_T) - 0.2)
    r_o = geom.d_o / 2.0
    h_f = r_eq - r_o
    Nu_do = (
        0.134
        * (Re_do ** 0.681)
        * (Pr_a ** 0.333)
        * (((geom.S_f - geom.t_f) / h_f) ** 0.200)
        * (((geom.S_f - geom.t_f) / geom.t_f) ** 0.1134)
    )
    h_o = Nu_do * aire.k / geom.d_o

    # Eficiencia de aletas: Schmidt
    relacion_r = r_eq / r_o
    phi = (relacion_r - 1.0) * (1.0 + 0.35 * math.log(relacion_r))
    m_aleta = math.sqrt(2.0 * h_o / (mat.k_Al * geom.t_f))
    arg_schmidt = m_aleta * r_o * phi
    eta_f = math.tanh(arg_schmidt) / arg_schmidt
    eta_o = 1.0 - (A_f / A_o) * (1.0 - eta_f)
    R_conv_ext = 1.0 / (eta_o * h_o * A_o)

    # Caída de presión del aire: Robinson-Briggs
    f_s = (
        18.93
        * (Re_do ** -0.316)
        * ((geom.S_T / geom.d_o) ** -0.927)
        * ((geom.S_T / geom.S_L) ** 0.515)
    )
    dp_a_calc = f_s * (G_max ** 2) * geom.N_filas / (2.0 * aire.rho)

    # Caudal y potencia de ventilación
    V_a_m3s = op.m_a / aire.rho
    V_a_m3h = V_a_m3s * 3600.0
    W_aire_exp = V_a_m3s * op.dp_a_exp
    W_el_55_75 = W_aire_exp / (0.55 * 0.75)
    W_el_70_85 = W_aire_exp / (0.70 * 0.85)
    eta_impl = W_aire_exp / op.W_fan_exp

    return {
        "Q_a": Q_a,
        "error_balance_pct": error_balance_pct,
        "delta_Cu": delta_Cu,
        "A_fr": A_fr,
        "A_cs": A_cs,
        "A_cs_impl": A_cs_impl,
        "G_max": G_max,
        "L_ocupado": L_ocupado,
        "A_f1": A_f1,
        "A_f": A_f,
        "A_b": A_b,
        "A_o": A_o,
        "A_i": A_i,
        "relacion_Ao_Ai": A_o / A_i,
        "A_o_exp": A_o_exp,
        "Re_do": Re_do,
        "Pr_a": Pr_a,
        "r_eq": r_eq,
        "h_f": h_f,
        "Nu_do": Nu_do,
        "h_o": h_o,
        "phi": phi,
        "m_aleta": m_aleta,
        "eta_f": eta_f,
        "eta_o": eta_o,
        "R_conv_ext": R_conv_ext,
        "f_s": f_s,
        "dp_a_calc": dp_a_calc,
        "V_a_m3s": V_a_m3s,
        "V_a_m3h": V_a_m3h,
        "W_aire_exp": W_aire_exp,
        "W_el_55_75": W_el_55_75,
        "W_el_70_85": W_el_70_85,
        "eta_impl": eta_impl,
    }


# INTEGRACIÓN TÉRMICA (RESISTENCIAS, U_o, LMTD Y VERIFICACIÓN)
# =============================================================================

def calcular_lmtd(dT1: float, dT2: float) -> float:
    """Calcula la diferencia media logarítmica de temperaturas."""
    if abs(dT1 - dT2) < 1e-9:
        return dT1
    return (dT1 - dT2) / math.log(dT1 / dT2)


def integrar_termica(
    op: CondicionesOperacion,
    aire: PropiedadesAire,
    mat: PropiedadesMateriales,
    geom: GeometriaCondensador,
    res_ref: Dict[str, float],
    res_aire: Dict[str, float],
    F_zonas: Tuple[float, float, float] = (1.0, 1.0, 1.0),
) -> Dict[str, float]:
    """Ensambla resistencias térmicas, U_o por zona, LMTD y verificación de área."""
    L_tot = geom.N_t * geom.W_c
    A_o = res_aire["A_o"]
    A_i = res_aire["A_i"]
    h_o = res_aire["h_o"]
    eta_o = res_aire["eta_o"]

    R_pared = math.log(geom.d_o / geom.d_i) / (2.0 * math.pi * mat.k_Cu * L_tot)
    Ao_Rpared = A_o * R_pared
    R_ext_area = 1.0 / (eta_o * h_o)
    R_fo_area = geom.R_fo / eta_o
    R_fi_area = (A_o / A_i) * geom.R_fi

    def calc_Uo(h_i: float) -> float:
        R_int_area = A_o / (h_i * A_i)
        return 1.0 / (R_int_area + R_fi_area + Ao_Rpared + R_ext_area + R_fo_area)

    U_o1 = calc_Uo(res_ref["h_i1"])
    U_o2 = calc_Uo(res_ref["h_i2"])
    U_o3 = calc_Uo(res_ref["h_i3"])
    U_o_techo = eta_o * h_o

    # Escenario optimista de referencia por zonas (caudal total fresco en cada zona)
    T_c = res_ref["T_c"]
    Q_1, Q_2, Q_3 = res_ref["Q_1"], res_ref["Q_2"], res_ref["Q_3"]
    F1, F2, F3 = F_zonas

    # Zona 1: descalentamiento
    T_as1 = op.T_ae + Q_1 / (op.m_a * aire.cp)
    LMTD_1 = calcular_lmtd(op.T_2_est - T_as1, T_c - op.T_ae)
    A_req1 = Q_1 / (U_o1 * F1 * LMTD_1)

    # Zona 2: condensación isotérmica
    T_as2 = op.T_ae + Q_2 / (op.m_a * aire.cp)
    LMTD_2 = calcular_lmtd(T_c - op.T_ae, T_c - T_as2)
    A_req2 = Q_2 / (U_o2 * F2 * LMTD_2)

    # Zona 3: subenfriamiento
    T_as3 = op.T_ae + Q_3 / (op.m_a * aire.cp)
    LMTD_3 = calcular_lmtd(T_c - T_as3, op.T_3_hip - op.T_ae)
    A_req3 = Q_3 / (U_o3 * F3 * LMTD_3)

    A_req_tot = A_req1 + A_req2 + A_req3
    relacion_Areq_Ao = A_req_tot / A_o
    cumple = A_o >= A_req_tot

    # Comparación con referencia experimental
    A_req_exp = op.Q_c_exp / (op.U_o_exp * op.dT_lm_exp)
    U_necesario = op.Q_c_exp / (A_o * op.dT_lm_exp)

    return {
        "L_tot": L_tot,
        "R_pared": R_pared,
        "Ao_Rpared": Ao_Rpared,
        "U_o1": U_o1,
        "U_o2": U_o2,
        "U_o3": U_o3,
        "U_o_techo": U_o_techo,
        "T_as1": T_as1,
        "LMTD_1": LMTD_1,
        "A_req1": A_req1,
        "T_as2": T_as2,
        "LMTD_2": LMTD_2,
        "A_req2": A_req2,
        "T_as3": T_as3,
        "LMTD_3": LMTD_3,
        "A_req3": A_req3,
        "A_req_tot": A_req_tot,
        "relacion_Areq_Ao": relacion_Areq_Ao,
        "cumple": cumple,
        "A_req_exp": A_req_exp,
        "U_necesario": U_necesario,
    }


# CONSTRUCTIVO, EVALUACIÓN ECONÓMICA (LCC) Y AMBIENTAL (ACV)
# =============================================================================

def evaluar_constructivo_lcc_acv(
    geom: GeometriaCondensador,
    mat: PropiedadesMateriales,
    W_el_est: float,
    W_fan_exp: float,
    tasa_descuento: float = 0.0,
) -> Dict[str, float]:
    """Calcula espesor mínimo, masas, inversión, ahorro VFD, LCC a 15 años y ACV."""
    # 1. Verificación preliminar de espesor de pared (pared delgada y fórmula con Ej, y)
    d_o_mm = geom.d_o * 1000.0
    t_nom_mm = (geom.d_o - geom.d_i) / 2.0 * 1000.0
    t_min_simp_mm = (mat.P_diseno_MPa * d_o_mm) / (2.0 * mat.sigma_adm_MPa)
    t_min_cod_mm = (mat.P_diseno_MPa * d_o_mm) / (
        2.0 * mat.sigma_adm_MPa * mat.E_junta + 2.0 * mat.y_temp * mat.P_diseno_MPa
    )

    # 2. Estimación geométrica de masas base
    V_Cu_recto = geom.N_t * geom.W_c * math.pi * (geom.d_o**2 - geom.d_i**2) / 4.0
    m_Cu_recto = V_Cu_recto * mat.rho_Cu
    m_Al_placas = (
        geom.N_f
        * (geom.H_c * geom.D_c - geom.N_t * math.pi * (geom.d_o**2) / 4.0)
        * geom.t_f
        * mat.rho_Al
    )
    m_carcasa = 0.600 * 0.0012 * mat.rho_acero  # 0,600 m² × 1,2 mm

    # Masas asignadas del despiece final (44 tubos / 232 aletas)
    m_Cu_cad, m_Al_cad, m_acero_cad, m_otros_cad = 7.51, 6.46, 5.65, 0.60
    m_intercambiador_cad = m_Cu_cad + m_Al_cad + m_acero_cad + m_otros_cad
    m_ventiladores = 2 * 2.20
    m_total_cad = m_intercambiador_cad + m_ventiladores

    # 3. Evaluación económica y LCC (15 años, 8.000 h/año, 950 COP/kWh)
    horas_ano = 8000.0
    tarifa_cop = 950.0
    vida_util = 15

    C_0 = 608_000 + 150_000 + 500_000 + 600_000 + 500_000 + 354_000  # 2.712.000 COP
    C_mant_anual = 4 * 80_000 + 150_000  # 470.000 COP/año
    C_rep_vent = 500_000  # Año 7

    # Energía ventilación (base estimada 68,42 W vs medida 195 W)
    E_fan_est = (W_el_est / 1000.0) * horas_ano
    C_E_est = E_fan_est * tarifa_cop
    E_fan_med = (W_fan_exp / 1000.0) * horas_ano
    C_E_med = E_fan_med * tarifa_cop

    # Ahorro potencial VFD al 80 % de velocidad (leyes de afinidad)
    W_80 = W_el_est * (0.80 ** 3)
    dE_vfd = ((W_el_est - W_80) / 1000.0) * horas_ano
    dC_vfd = dE_vfd * tarifa_cop

    # Costo económico de NO limpiar (polvo 1.000 g: +0,253 kW)
    dP_sucio_kW = 1.284 - 1.031  # 0,253 kW (compresor + ventiladores)
    dE_sucio_8000 = dP_sucio_kW * horas_ano
    dC_no_limpiar = dE_sucio_8000 * tarifa_cop

    # LCC valor presente (i = tasa_descuento; i = 0 => nominal)
    def calcular_lcc(C_E_anual: float) -> float:
        total = C_0
        for t in range(1, vida_util + 1):
            c_rep_t = C_rep_vent if t == 7 else 0.0
            total += (C_E_anual + C_mant_anual + c_rep_t) / ((1.0 + tasa_descuento) ** t)
        return total

    LCC_declarado = 2_712_000 + 8_205_000 + 7_050_000 + 500_000
    LCC_exacto_est = calcular_lcc(C_E_est)
    LCC_exacto_med = calcular_lcc(C_E_med)

    # 4. Evaluación ambiental (ACV simplificado)
    # Huella incorporada de materiales del intercambiador CAD [kg CO2e]
    co2_fab_Cu = m_Cu_cad * 3.80
    co2_fab_Al = m_Al_cad * 8.20
    co2_fab_acero = m_acero_cad * 2.60
    co2_fab_otros = m_otros_cad * 3.50
    co2_fab_sub = co2_fab_Cu + co2_fab_Al + co2_fab_acero + co2_fab_otros

    # Emisiones operativas (factor red Colombia histórico XM = 0,16438 kg CO2/kWh)
    EF_red = 0.16438
    P_limpio_kW = 0.836 + 0.195  # 1,031 kW
    P_sucio_kW = 1.070 + 0.214   # 1,284 kW

    co2_op_limpio_8000 = P_limpio_kW * horas_ano * EF_red
    co2_op_sucio_extra_8000 = dP_sucio_kW * horas_ano * EF_red
    co2_op_sucio_extra_8760 = dP_sucio_kW * 8760.0 * EF_red

    # Escenario ilustrativo de fuga de R507A (0,2 kg/año, GWP = 3.985)
    fuga_kg_ano = 0.2
    GWP_R507A = 3985.0
    co2_fuga_ano = fuga_kg_ano * GWP_R507A

    return {
        "t_nom_mm": t_nom_mm,
        "t_min_simp_mm": t_min_simp_mm,
        "t_min_cod_mm": t_min_cod_mm,
        "m_Cu_recto": m_Cu_recto,
        "m_Al_placas": m_Al_placas,
        "m_carcasa": m_carcasa,
        "m_intercambiador_cad": m_intercambiador_cad,
        "m_total_cad": m_total_cad,
        "C_0": C_0,
        "C_mant_anual": C_mant_anual,
        "E_fan_est": E_fan_est,
        "C_E_est": C_E_est,
        "E_fan_med": E_fan_med,
        "C_E_med": C_E_med,
        "W_80": W_80,
        "dE_vfd": dE_vfd,
        "dC_vfd": dC_vfd,
        "dE_sucio_8000": dE_sucio_8000,
        "dC_no_limpiar": dC_no_limpiar,
        "LCC_declarado": LCC_declarado,
        "LCC_exacto_est": LCC_exacto_est,
        "LCC_exacto_med": LCC_exacto_med,
        "co2_fab_sub": co2_fab_sub,
        "co2_op_limpio_8000": co2_op_limpio_8000,
        "co2_op_sucio_extra_8000": co2_op_sucio_extra_8000,
        "co2_op_sucio_extra_8760": co2_op_sucio_extra_8760,
        "co2_fuga_ano": co2_fuga_ano,
        "co2_op_limpio_15a": co2_op_limpio_8000 * vida_util,
        "co2_sucio_extra_15a": co2_op_sucio_extra_8000 * vida_util,
        "co2_fuga_15a": co2_fuga_ano * vida_util,
    }

# REPORTE
# =============================================================================

def imprimir_reporte_completo(
    geom: GeometriaCondensador,
    op: CondicionesOperacion,
    aire: PropiedadesAire,
    r507: PropiedadesR507A,
    mat: PropiedadesMateriales,
    mostrar_lcc_acv: bool = True,
) -> None:
    """Ejecuta todos los módulos para una geometría dada e imprime resultados."""
    ref = calcular_lado_refrigerante(op, r507, geom)
    air = calcular_lado_aire(op, aire, mat, geom)
    ter = integrar_termica(op, aire, mat, geom, ref, air)

    sep = "=" * 78
    print(f"\n{sep}")
    print(f"CONFIGURACIÓN EVALUADA: {geom.nombre}")
    print(f"{sep}")

    print("\n[MÓDULO 2] LADO REFRIGERANTE (R507A - TUBOS)")
    print(f"  T_c deducida (LMTD exp):   {fmt(ref['T_c'], 3)} °C")
    print(f"  Entalpías [kJ/kg]:         h_2 = {fmt(ref['h_2'], 3)} | h_g = {fmt(ref['h_g'], 3)} | "
          f"h_f = {fmt(ref['h_f'], 3)} | h_3 = {fmt(ref['h_3'], 2)}")
    print(f"  Cargas por zona [W]:       Q_1 = {fmt(ref['Q_1'], 2)} | Q_2 = {fmt(ref['Q_2'], 2)} | "
          f"Q_3 = {fmt(ref['Q_3'], 2)} | Suma = {fmt(ref['Q_1']+ref['Q_2']+ref['Q_3'], 2)}")
    print(f"  Flujo másico interno G:    {fmt(ref['G'], 2)} kg/(m²·s)  (N_circuitos = {geom.N_circuitos})")
    print(f"  Zona 1 (Mikheev):          Re = {fmt(ref['Re_1'], 0)} | Pr = {fmt(ref['Pr_1'], 2)} | "
          f"h_i,1 = {fmt(ref['h_i1'], 1)} W/(m²·K)")
    print(f"  Zona 2 (Boyko-Kruzhilin):  r = {fmt(ref['r_dens'], 2)} | h_ext = {fmt(ref['h_i2_extremos'], 1)} | "
          f"h_i,2 (integral) = {fmt(ref['h_i2'], 1)} W/(m²·K)")
    print(f"  Zona 3 (Mikheev):          Re = {fmt(ref['Re_3'], 0)} | Pr = {fmt(ref['Pr_3'], 2)} | "
          f"h_i,3 = {fmt(ref['h_i3'], 1)} W/(m²·K)")
    print(f"  dp_r calculado (modelo):   {fmt(ref['dp_r_modelo'], 1)} Pa  "
          f"(referencia informe: {fmt(ref['dp_r_informe'], 0)} Pa)")

    print("\n[MÓDULO 3] LADO AIRE (ALETAS - BRIGGS-YOUNG, SCHMIDT Y ROBINSON-BRIGGS)")
    print(f"  Balance aire Q_a:          {fmt(air['Q_a'], 2)} W  "
          f"(dif. vs 2.800 W: {fmt(air['error_balance_pct'], 2)} %)")
    print(f"  Áreas de paso [m²]:        A_fr = {fmt(air['A_fr'], 5)} | A_cs = {fmt(air['A_cs'], 6)} | "
          f"A_cs,impl = {fmt(air['A_cs_impl'], 5)}")
    print(f"  Cabida axial de aletas:    L_ocup = {fmt(air['L_ocupado'], 4)} m <= {fmt(geom.W_c, 2)} m")
    print(f"  Superficies [m²]:          A_f = {fmt(air['A_f'], 4)} | A_b = {fmt(air['A_b'], 4)} | "
          f"A_o = {fmt(air['A_o'], 4)} | A_i = {fmt(air['A_i'], 5)} (A_o/A_i = {fmt(air['relacion_Ao_Ai'], 2)})")
    print(f"  Flujo y Briggs-Young:      G_max = {fmt(air['G_max'], 4)} kg/(m²·s) | "
          f"Re_do = {fmt(air['Re_do'], 2)} | Pr_a = {fmt(air['Pr_a'], 5)}")
    print(f"  Convección exterior:       Nu_do = {fmt(air['Nu_do'], 4)} | h_o = {fmt(air['h_o'], 3)} W/(m²·K)")
    print(f"  Eficiencia Schmidt:        eta_f = {fmt(air['eta_f']*100, 2)} % | "
          f"eta_o = {fmt(air['eta_o']*100, 2)} %")
    print(f"  Robinson-Briggs dp_a:      f_s = {fmt(air['f_s'], 5)} | "
          f"dp_a,calc = {fmt(air['dp_a_calc'], 3)} Pa  (exp: {fmt(op.dp_a_exp, 1)} Pa)")
    print(f"  Ventilación:               V_a = {fmt(air['V_a_m3h'], 2)} m³/h | "
          f"W_aire = {fmt(air['W_aire_exp'], 2)} W | W_el(0,55/0,75) = {fmt(air['W_el_55_75'], 2)} W")

    print("\n[MÓDULO 4] INTEGRACIÓN TÉRMICA Y VERIFICACIÓN DE ÁREA")
    print(f"  Coeficientes U_o [W/m²K]:  U_o,1 = {fmt(ter['U_o1'], 3)} | U_o,2 = {fmt(ter['U_o2'], 3)} | "
          f"U_o,3 = {fmt(ter['U_o3'], 3)}  (techo eta_o·h_o = {fmt(ter['U_o_techo'], 3)})")
    print(f"  LMTD por zona [K]:         Z1 = {fmt(ter['LMTD_1'], 3)} | Z2 = {fmt(ter['LMTD_2'], 3)} | "
          f"Z3 = {fmt(ter['LMTD_3'], 3)}")
    print(f"  Áreas requeridas [m²]:     A_1 = {fmt(ter['A_req1'], 3)} | A_2 = {fmt(ter['A_req2'], 3)} | "
          f"A_3 = {fmt(ter['A_req3'], 3)} | A_req,tot = {fmt(ter['A_req_tot'], 3)}")
    estado = "CUMPLE (A_o >= A_req)" if ter["cumple"] else "NO CUMPLE (A_o < A_req)"
    print(f"  Verificación geométrica:   A_req / A_o = {fmt(ter['relacion_Areq_Ao'], 3)} -> {estado}")
    print(f"  Contraste experimental:    A_exp = {fmt(air['A_o_exp'], 3)} m² | "
          f"A_req,exp = {fmt(ter['A_req_exp'], 3)} m² | U_necesario = {fmt(ter['U_necesario'], 3)} W/(m²·K)")

    if mostrar_lcc_acv:
        eco = evaluar_constructivo_lcc_acv(geom, mat, air["W_el_55_75"], op.W_fan_exp)
        print("\n[MÓDULO 5] CONSTRUCTIVO, ECONÓMICO (LCC) Y AMBIENTAL (ACV)")
        print(f"  Espesor de pared [mm]:     t_min(simp) = {fmt(eco['t_min_simp_mm'], 3)} | "
              f"t_min(Ej,y) = {fmt(eco['t_min_cod_mm'], 3)} | t_nom = {fmt(eco['t_nom_mm'], 2)}")
        print(f"  Masas geométricas [kg]:    Cu recto = {fmt(eco['m_Cu_recto'], 2)} | "
              f"Al placas = {fmt(eco['m_Al_placas'], 2)} | Carcasa = {fmt(eco['m_carcasa'], 2)}")
        print(f"  Masa CAD total [kg]:       Intercambiador = {fmt(eco['m_intercambiador_cad'], 2)} | "
              f"Conjunto con ventiladores = {fmt(eco['m_total_cad'], 2)}")
        print(f"  Inversión C_0 [COP]:       {fmt(eco['C_0'], 0)}")
        print(f"  Energía/año (68,42 W):     {fmt(eco['E_fan_est'], 2)} kWh/año -> {fmt(eco['C_E_est'], 0)} COP/año")
        print(f"  Energía/año (195 W exp):   {fmt(eco['E_fan_med'], 2)} kWh/año -> {fmt(eco['C_E_med'], 0)} COP/año")
        print(f"  Ahorro VFD al 80 %:        W_80 = {fmt(eco['W_80'], 2)} W | "
              f"{fmt(eco['dE_vfd'], 1)} kWh/año -> {fmt(eco['dC_vfd'], 0)} COP/año")
        print(f"  Mantenimiento vs sucio:    Preventivo = {fmt(eco['C_mant_anual'], 0)} COP/año | "
              f"Sobrecosto sin limpiar = {fmt(eco['dC_no_limpiar'], 0)} COP/año")
        print(f"  LCC a 15 años (i=0) [COP]: Declarado = {fmt(eco['LCC_declarado'], 0)} | "
              f"Recalc (68,42 W) = {fmt(eco['LCC_exacto_est'], 0)} | Base exp (195 W) = {fmt(eco['LCC_exacto_med'], 0)}")
        print(f"  ACV fabricación [kg CO2e]: {fmt(eco['co2_fab_sub'], 2)} (intercambiador CAD)")
        print(f"  ACV operación [kg CO2e/a]: Limpio (8.000 h) = {fmt(eco['co2_op_limpio_8000'], 1)} | "
              f"Polvo +0,253 kW (8.000 h) = +{fmt(eco['co2_op_sucio_extra_8000'], 1)} | "
              f"(8.760 h) = +{fmt(eco['co2_op_sucio_extra_8760'], 1)}")
        print(f"  ACV fuga R507A (0,2 kg/a): +{fmt(eco['co2_fuga_ano'], 1)} kg CO2e/año "
              f"({fmt(eco['co2_fuga_15a'], 0)} kg CO2e en 15 años)")


if __name__ == "__main__":
    op_limpio = CondicionesOperacion()
    aire_ref = PropiedadesAire()
    r507_ref = PropiedadesR507A()
    mat_ref = PropiedadesMateriales()

    # Caso A: Geometría térmica preliminar del informe (20 tubos / 193 aletas)
    geom_preliminar = GeometriaCondensador(
        nombre="Haz térmico preliminar (20 tubos / 193 aletas)",
        W_c=0.58, H_c=0.29, D_c=0.12,
        d_o=0.010, d_i=0.008,
        N_t=20, N_circuitos=2, N_filas=2,
        N_f=193, S_T=0.030, S_L=0.030, S_f=0.003, t_f=0.0003,
    )

    # Caso B: Rediseño constructivo CAD de planos finales (44 tubos / 232 aletas)
    geom_cad_final = GeometriaCondensador(
        nombre="Rediseño constructivo CAD (44 tubos / 232 aletas, 4x11 al tresbolillo)",
        W_c=0.58, H_c=0.29, D_c=0.12,
        d_o=0.010, d_i=0.008,
        N_t=44, N_circuitos=2, N_filas=4,
        N_f=232, S_T=0.025, S_L=0.022, S_f=0.0025, t_f=0.0003,
    )

    imprimir_reporte_completo(geom_preliminar, op_limpio, aire_ref, r507_ref, mat_ref, mostrar_lcc_acv=False)
    imprimir_reporte_completo(geom_cad_final, op_limpio, aire_ref, r507_ref, mat_ref, mostrar_lcc_acv=True)