import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.io as pio
import plotly.graph_objects as go
from scipy import stats
import base64

st.set_page_config(
    page_title="Earth 2.0",
    page_icon="🌍",
    layout="wide"
)

def plotly_template():
    pio.templates["earth2"] = go.layout.Template(
        layout=dict(
            paper_bgcolor="#080D19",
            plot_bgcolor="#0B1220",
            font_color="#E2E8F0",
            font_family="Arial",
            font_size=14,
            title_x=0.5,
            title_font_size=22,
            xaxis_gridcolor="#263449",
            yaxis_gridcolor="#263449",
            colorway=[
                "#22D3EE", # cyan
                "#A855F7", # violet
                "#60A5FA", # blue
                "#EC4899", # magenta
                "#FBBF24", # amber
                "#2DD4BF"  # teal
            ]
        )
    )
    pio.templates.default = "plotly_dark+earth2"

def set_background():

    with open ("background.jpg", "rb") as file:
        image = base64.b64encode(file.read()).decode()

    st.markdown(f"""
    <style>
    .stApp {{
        background-image: linear-gradient(
            rgba(8, 13, 25, 0.90),
            rgba(8, 13, 25, 0.90)
        ), url("data:image/jpeg;base64,{image}");
        background-size: cover;
        background-position: center;
        background-attachment: fixed;
    }}

    .stMainBlockContainer {{
        padding-top: 2rem;
        padding-bottom: 1rem;
    }}

    hr {{
        margin-top: 0.5rem;
        margin-bottom:0.5rem;
    }}

    </style>
    """, unsafe_allow_html=True)

df = pd.read_csv("exoplanets_cleaned.csv") # main data frame
df_solar = pd.read_csv("SolarSystem.csv") # solar system
df_earthlike = pd.read_csv("EarthlikeCandidates.csv") # extracted from main df

# Plots:
# Section "Age of discovery"
def exoplanets_disc_per_year(df):
        
        discoveries_per_year = df["disc_year"].value_counts().sort_index()
        
        fig = px.bar(
            x=discoveries_per_year.index,
            y=discoveries_per_year.values,
            title="Exoplanet discoveries per year",
            labels={"x": "Discovery year", "y": "Number of exoplanets"}
        )
        return fig
def cumulative_discoveries(df):
    discoveries_per_year = df["disc_year"].value_counts().sort_index()
    cumulative_discoveries = discoveries_per_year.cumsum()

    fig = px.line(
    x=cumulative_discoveries.index,
    y=cumulative_discoveries.values,
    title="Cumulative exoplanet discoveries",
    labels={"x": "Year", "y": "Total known exoplanets"},
    markers=True,
    )

    return fig
def discoveries_per_method(df):
    discoveries_per_method = df["discoverymethod"].value_counts()
    fig = px.bar(
    x=discoveries_per_method.values,
    y=discoveries_per_method.index,
    orientation="h",
    title="Exoplanet discoveries by method",
    labels={"x": "Number of exoplanets", "y": "Discovery Method"},
    color=discoveries_per_method.index,
    text_auto=True,
    )
    fig.update_layout(
        yaxis_autorange="reversed",
        showlegend=False
    )
    return fig
def sky_animation(df):

    frames = []

    for year in sorted(df["disc_year"].dropna().unique()):
        data = df[df["disc_year"] <= year].copy()
        data["Year"] = int(year)
        frames.append(data)

    data = pd.concat(frames, ignore_index=True)

    fig = px.scatter(
        data,
        x="ra",
        y="dec",
        animation_frame="Year",
        animation_group="pl_name",
        hover_name="pl_name",
        hover_data=["disc_year", "discoverymethod"],
        range_x=[0, 360],
        range_y=[-90, 90],
        opacity=0.5,
        labels={
            "ra": "Right ascension [°]",
            "dec": "Declination [°]"
        },
        title="Mapping exoplanet discoveries over time",
        height=600
    )
    fig.update_traces(marker_size=4)

    return fig

# Section "Exploring alien worlds"
def planet_radius(df):
    fig = px.histogram(
    df,
    x="pl_rade",
    title="Distribution of planet radii",
    labels={"pl_rade": "Radius [Earth radii]"},
    range_x=[0, 25],
    )

    fig.update_traces(xbins_size=0.1)
    fig.add_vline(x=1, line_color="#EC4899", annotation_text="Earth")
    fig.add_vline(x=10.973, line_color="#FBBF24", annotation_text="Jupiter")

    return fig
def planet_mass(df, lower, upper, bin_size):

    data = df[(df["pl_bmasse"] > lower) & (df["pl_bmasse"] <= upper)]

    fig = px.histogram(
        data,
        x="pl_bmasse",
        title=f"Planet masses ({lower}-{upper} Earth masses)",
        labels={"pl_bmasse": "Mass [Earth masses]"},
        range_x=[lower, upper],
    )
    fig.update_traces(xbins_size=bin_size)

    return fig
def mass_radius(df):

    fig = px.scatter(
        df,
        x="pl_bmasse",
        y="pl_rade",
        color="pl_bmassprov",
        hover_name="pl_name",
        log_x=True,
        log_y=True,
        opacity=0.5,
        title="Mass-radius relationship",
        labels={
            "pl_bmasse": "Mass [Earth masses]",
            "pl_rade": "Radius [Earth radii]",
            "pl_bmassprov": "Mass calculation"
        },
    )
    fig.update_traces(marker_size=4)
    fig.update_xaxes(dtick=1)
    fig.update_yaxes(dtick=1)

    return fig
def planets_per_system(df):

    data = df.drop_duplicates(subset="systemid")
    counts = data["sy_pnum"].value_counts().sort_index()

    fig = px.bar(
        x=counts.index,
        y=counts.values,
        title="Number of planets per system",
        labels={
            "x": "Known planets per system",
            "y": "Number of systems"
        },
    )
    fig.update_xaxes(dtick=1)

    return fig
def correlation_heatmap(df, method="pearson"):
    columns = ["pl_bmasse", "pl_rade", "pl_orbper",
        "pl_insol", "pl_eqt", "st_mass",
        "st_rad", "st_teff", "sy_dist"]

    corr = df[columns].corr(method=method)
    mask = np.triu(np.ones(corr.shape, dtype=bool))
    corr = corr.mask(mask)
    corr = corr.iloc[1:, :-1]

    fig = px.imshow(
        corr,
        text_auto=".2f",
        color_continuous_scale="RdBu_r",
        zmin=-1,
        zmax=1,
        title=f"{method.capitalize()} correlation",
        height=420
    )

    return fig

# Section "The stars they orbit"
def stellar_mass(df):

    data = df.drop_duplicates(subset="hostid")

    fig = px.histogram(
        data,
        x="st_mass",
        title="Distribution of host star masses",
        labels={"st_mass": "Stellar mass [Solar masses]"},
    )
    fig.update_traces(xbins_size=0.01)
    fig.add_vline(
        x=1,
        line_color="#FBBF24",
        annotation_text="Sun"
    )
    return fig
def hr_diagram(df):

    data = df.drop_duplicates(subset="hostid")

    fig = px.scatter(
        data,
        x="st_teff",
        y="st_lum",
        hover_name="hostname",
        opacity=0.5,
        render_mode="svg",
        title="Hertzsprung-Russell diagram",
        labels={
            "st_teff": "Stellar temperature [K]",
            "st_lum": "Log luminosity [Solar luminosities]"
        },
    )
    fig.update_traces(marker_size=4)
    fig.update_xaxes(autorange="reversed")
    fig.add_scatter(
        x=[5772],
        y=[0],
        mode="markers+text",
        name="Sun",
        text=["Sun"],
        textposition="top center",
        marker=dict(size=14, color="#FBBF24"),
        zorder=10
    )
    return fig

# Section "The search for Earth-like planet"
def earthlike_scatter(df, df_solar):
    data = df.dropna(subset=["pl_rade", "pl_insol"])
    data = data[(data["pl_rade"] > 0) & (data["pl_insol"] > 0)] # only positive data.

    solar = df_solar.copy()
    # Calculation dor relative solar radiation for solar system planets:
    # (Solar system planets are not included in NASA exoplanet data set)
    solar["pl_insol"] = 1 / solar["pl_orbsmax"]**2  

    candidates = data[
        data["pl_rade"].between(0.5, 1.5) &
        data["pl_insol"].between(0.356, 1.107)
    ]

    fig = px.scatter(
        data,
        x="pl_insol",
        y="pl_rade",
        hover_name="pl_name",
        log_x=True,
        log_y=True,
        opacity=0.4,
        render_mode="svg",
        title="The search for Earth 2.0",
        labels={
            "pl_insol": "Incident stellar flux [Earth = 1]",
            "pl_rade": "Planet radius [Earth radii]"
        },
        height=600
    )
    fig.update_traces(
        marker_size=3 + 3 * np.sqrt(data["pl_rade"]),
        name="Exoplanets",
        showlegend=True
    )
    fig.add_scatter(
        x=candidates["pl_insol"],
        y=candidates["pl_rade"],
        mode="markers",
        text=candidates["pl_name"],
        hovertemplate="%{text}<extra></extra>",
        name="Earth-like candidates",
        marker=dict(
            size=9,
            color="#2DD4BF"
        )
    )
    fig.add_scatter(
        x=solar["pl_insol"],
        y=solar["pl_rade"],
        mode="markers+text",
        text=solar["pl_name"],
        textposition="top center",
        name="Solar system",
        marker=dict(
            size=3 + 3 * np.sqrt(solar["pl_rade"]),
            color="#FBBF24",
            line=dict(color="white", width=1)
        )
    )
    fig.add_scatter(
        x=[1],
        y=[1],
        mode="markers",
        name="Earth",
        marker=dict(
            size=12,
            color="#EC4899",
            line=dict(
                color="white",
                width=1
            )
        )
    )
    fig.add_shape(
        type="rect",
        x0=0.356,
        x1=1.107,
        y0=0.5,
        y1=1.5,
        fillcolor="#2DD4BF",
        opacity=0.1,
        line=dict(
            color="#2DD4BF",
            width=2
        ),
        layer="below"
    )
    fig.update_xaxes(dtick=1)
    fig.update_yaxes(dtick=1)

    return fig

# Sections:
    
def welcome(df):

    col1, col2, col3 = st.columns(3)
    col1.metric("Confirmed exoplanets", len(df))
    col2.metric("Planetary systems", df["systemid"].nunique())
    col3.metric("Discovery methods", df["discoverymethod"].nunique())

    st.divider()
    col1, col2, col3 = st.columns(3)

    with col1:
        st.header("The motivation")
        st.markdown("""
        Are we living on a unique planet, or is Earth just one 
        of many similar worlds?

        The discovery of planets beyond our solar system
        has opened new possibilities in the search 
        for potentially habitable worlds.
        """)

        st.header("Scientific background")
        st.markdown("""
        **Exoplanet:** A planet located outside of our solar system.

        **Habitable zone:** The region around a star where liquid water
        could exist on a planet's surface, provided suitable atmospheric conditions.

        **Earth-like planet:** In this project, a planet with a radius
        and received stellar energy (radiation) comparable to Earth.
        """)
       
    with col2:

        st.header("Our mission")
        st.info("""
        How close has humanity come to discovering a second Earth,
        and how does our technology influence the worlds we discover?
        """)
        st.divider()

        st.header("Data and core assumptions")
        st.markdown("""
        **Data source:** Nasa Exoplanet Archive https://exoplanetarchive.ipac.caltech.edu/

        **Methodology:** Exploratory data analysis and statistical analysis

        **Core assumptions and limitations:**
        - The catalogue represents discovered planets, not all existing planets.
        - Discovery methods introduce observational biases.
        - Some planetary characteristics are missing or model-derived.
        - Earth-like characteristics do not necessarily imply habitability.
        """)

    with col3:
        st.image("exoplanet.jpg", width=700)
        st.caption("Kepler-186f, the First Earth-size Planet in the Habitable Zone (Artist’s Concept)")
        st.caption("Source: https://science.nasa.gov/photojournal/kepler-186f-the-first-earth-size-planet-in-the-habitable-zone-artists-concept/")
    
    st.caption("Background picture: Hubble extrasolar planet search field in Sagittarius")
    st.caption("Source: https://esahubble.org/images/heic0612d/")

def age_of_discovery(df):

    tab1, tab2 = st.tabs(["Discovery overview", "Exploring the sky"])

    with tab1:

        col1, col2 = st.columns(2)

        with col1:
            st.plotly_chart(exoplanets_disc_per_year(df), theme=None)

        with col2:
            st.plotly_chart(cumulative_discoveries(df), theme=None)

        st.plotly_chart(discoveries_per_method(df), theme=None)

    with tab2:
        st.plotly_chart(sky_animation(df), theme=None)

def exploring_alien_worlds(df):

    tab1, tab2 = st.tabs(["Planetary diversity", "Statistical analysis"])

    with tab1:
        col1, col2, col3 = st.columns(3)

        with col1:
            st.plotly_chart(planet_radius(df), theme=None)
        with col2:
            st.plotly_chart(planet_mass(df, 0, 30, 0.25), theme=None)
        with col3:
            st.plotly_chart(planet_mass(df, 30, 15000, 100), theme=None)

        col1, col2 = st.columns([2, 1])
        with col1:
            st.plotly_chart(mass_radius(df), theme=None)
        with col2:
            st.plotly_chart(planets_per_system(df), theme=None)

    with tab2:

        col1, col2 = st.columns(2)
        with col1:
            st.plotly_chart(correlation_heatmap(df, "pearson"), theme=None)
        with col2:
            st.plotly_chart(correlation_heatmap(df, "spearman"), theme=None)

        st.markdown("""
        **Pearson correlation** measures the strength and direction
        of a linear relationship between two variables.

        **Spearman correlation** measures the strength and direction
        of a monotonic relationship based on ranked values.

        Both coefficients range from -1 (perfect negative correlation)
        to +1 (perfect positive correlation).

        Correlation does not imply causation.
        """)
        st.info("""
        Spearman reveals substantially stronger correlations than Pearson
        for several planetary and stellar characteristics, suggesting
        nonlinear monotonic relationships. Some correlations may also
        be influenced by model-derived values.
        """)

def extreme_worlds(df):

    smallest = df.loc[df["pl_rade"].idxmin()]
    largest = df.loc[df["pl_rade"].idxmax()]
    heaviest = df.loc[df["pl_bmasse"].idxmax()]
    lightest = df.loc[df["pl_bmasse"].idxmin()]
    shortest = df.loc[df["pl_orbper"].idxmin()]
    longest = df.loc[df["pl_orbper"].idxmax()]

    col1, col2, col3 = st.columns(3)

    with col1:
        st.metric("Smallest planet", f'{smallest["pl_rade"]:.3f} Earth radii')
        st.caption(smallest["pl_name"])

    with col2:
        st.metric("Largest planet", f'{largest["pl_rade"]:.2f} Earth radii')
        st.caption(largest["pl_name"])

    with col3:
        st.metric("Most massive planet", f'{heaviest["pl_bmasse"]:.2f} Earth masses')
        st.caption(heaviest["pl_name"])

    st.divider()

    col1, col2, col3 = st.columns(3)

    with col1:
        st.metric("Least massive planet", f'{lightest["pl_bmasse"]:.4f} Earth masses')
        st.caption(lightest["pl_name"])

    with col2:
        st.metric("Shortest orbital period", f'{shortest["pl_orbper"] * 24:.2f} hours')
        st.caption(shortest["pl_name"])

    with col3:
        st.metric("Longest orbital period", f'{longest["pl_orbper"] / 365.25:.2f} years')
        st.caption(longest["pl_name"])

    st.divider()

    st.info("""
    These extremes illustrate the enormous diversity of known exoplanets.
    Some extreme values may be affected by measurement uncertainty
    or model-derived estimates.
    """)

def stars_they_orbit(df):
    col1, col2 = st.columns(2)

    with col1:
        st.plotly_chart(stellar_mass(df), theme=None)

    with col2:
        st.plotly_chart(hr_diagram(df), theme=None)

    col1, col2 = st.columns(2)

    with col1:
        st.markdown("""
        **Hertzsprung-Russell diagram:** A diagram showing the relationship
        between stellar temperature and luminosity.

        Most discovered exoplanet host stars have masses comparable to
        or smaller than our Sun. However, the observed distribution is
        influenced by stellar abundance and observational biases.

        Our discovered exoplanet host stars are concentrated
        predominantly around the main sequence.
        """)
        st.info("""
        Understanding the host star is essential when searching for
        Earth-like planets, as it determines the energy a planet receives.
        """)

    with col2:
        st.image("HR_diagram.jpg", width=500)
        st.caption("Hertzsprung-Russell Diagram")
        st.caption("Source: https://www.eso.org/public/images/eso0728c/")
            
def search_earthlike(df):
    st.plotly_chart(earthlike_scatter(df, df_solar), theme=None)

    col1, col2 = st.columns(2)

    with col1:
        st.markdown("""
        **Planetary radius criterion:**
        0.5 - 1.5 Earth radii
        """)

    with col2:
        st.markdown("""
        **Stellar radiation criterion:**
        0.356 - 1.107 Earth's incident stellar flux
        """)
    st.divider()

    st.caption("""
    The selection represents a simplified screening approach
    based on planetary radius and conservative habitable zone
    flux limits for a Sun-like star.
    Earth-like does not necessarily mean habitable.
    """)
    st.caption("Sources of criteria:")
    st.caption("https://science.nasa.gov/universe/exoplanets/about-half-of-sun-like-stars-could-host-rocky-potentially-habitable-planets/")
    st.caption("https://iopscience.iop.org/article/10.3847/1538-3881/abc418")
    st.caption("https://iopscience.iop.org/article/10.1088/2041-8205/787/2/L29")

def mission_conclusion(df, df_earthlike):

    data = df[(df["pl_rade"] > 0) & (df["pl_insol"] > 0)]
    percentage = len(df_earthlike) / len(data) * 100

    col1, col2, col3 = st.columns(3)

    col1.metric("Confirmed exoplanets", len(df))
    col2.metric("Earth-like candidates", len(df_earthlike))
    col3.metric("Candidate fraction", f"{percentage:.3f}%")
    st.divider()

    col1, col2 = st.columns(2)

    with col1:
        st.header("Mission results")
        st.markdown("""
        - Exoplanets exhibit an enormous diversity of physical
        and orbital characteristics.
        - Our discoveries are strongly influenced by our
        observation methods and technological capabilities.
        - Pearson and Spearman correlations show the importance
        of choosing the right scientific methods based on data.
        - Only a small fraction of discovered exoplanets
        meet our Earth-like selection criteria.
        """)
        st.header("Did we find Earth 2.0?")

        st.info("""
        We identified promising candidates, but comparable
        planetary radius and stellar radiation alone are
        not sufficient to establish habitability.
        """)
        st.caption("""
        !The results describe the catalogue, not the universe!
        """)

    with col2:
        st.header("Our Earth-like candidates")

        candidates = df_earthlike[[
            "pl_name",
            "pl_rade",
            "pl_bmasse",
            "pl_insol",
            "sy_dist"
        ]].sort_values("sy_dist")

        candidates["sy_dist"] = candidates["sy_dist"] * 3.26156 # pc to ly conversion

        candidates = candidates.rename(columns={
            "pl_name": "Planet",
            "pl_rade": "Radius [Earth]",
            "pl_bmasse": "Mass [Earth]",
            "pl_insol": "Flux [Earth]",
            "sy_dist": "Distance [ly]"
        })

        st.dataframe(
            candidates.round(3),
            hide_index=True,
        )

        st.caption("""
        Candidates ranked by distance from Earth.
        Some planetary characteristics are model-derived.
        """)

def dashboard():

    with st.sidebar:
        st.title("🌍 Earth 2.0")
        st.subheader("Discovery and Characteristics of Exoplanets")
        st.divider()

        page = st.radio("Mission navigation",
        ["Welcome", "Age of discovery", "Exploring alien worlds",
         "Extreme worlds", "The stars they orbit", "The search for Earth-like planet",
         "Mission conclusion"]
        )
        st.divider()
        st.caption("Data source: NASA exoplanet archive")
        st.caption("Constructor Nexademy Data Science & AI")

    if page == "Welcome":
        st.title("Earth 2.0")
        st.subheader("A data-driven search for another home")
        st.divider()

        welcome(df)

    elif page == "Age of discovery":
        st.title("Age of discovery")
        st.subheader("When and how we discovered exoplanets")
        st.divider()

        age_of_discovery(df)

    elif page == "Exploring alien worlds":
        st.title("Exploring alien worlds")
        st.subheader("The diversity of exoplanets")
        st.divider()

        exploring_alien_worlds(df)

    elif page == "Extreme worlds":
        st.title("Extreme worlds")
        st.subheader("Exploring the extremes of exoplanets")
        st.divider()

        extreme_worlds(df)

    elif page == "The stars they orbit":
        st.title("The stars they orbit")
        st.subheader("Understanding the host stars of exoplanets")
        st.divider()

        stars_they_orbit(df)

    elif page == "The search for Earth-like planet":
        st.title("The search for Earth-like planet")
        st.subheader("Searching for potential Earth 2.0")
        st.divider()

        search_earthlike(df)

    elif page == "Mission conclusion":
        st.title("Mission conclusion🚀")
        st.subheader("How close are we to finding the second Earth?")
        st.divider()

        mission_conclusion(df, df_earthlike)


plotly_template()
set_background()
dashboard()

