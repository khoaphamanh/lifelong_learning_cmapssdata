"""Interactive dashboard of the raw CMAPSS data, built with Panel and Plotly.

Run from the repository root; the dashboard opens at http://localhost:5006:

    python -m data.visualize [--port PORT] [--no_show]
"""

import argparse

import panel as pn

from .analysis import FEATURES, Analysis

pn.extension("plotly", "tabulator", loading_indicator=True, sizing_mode="stretch_width")

SIDEBAR_HELP = """
**x-axis**: *cycle* counts from the first cycle, *RUL* counts the cycles until
failure (reversed, failure on the right). Test series end at their true RUL.

**Color** of the dots: *RUL* or *cycle*, from purple (low) to yellow (high),
see the colorbar. RUL above 125, the cap of the training labels, is yellow.

**Normalize** standardizes every feature with the statistics of the train file.

Each figure has a camera button to download it as png.
"""


def plotly_pane(fig):
    """Wrap a plotly figure in a responsive Panel pane."""
    return pn.pane.Plotly(fig, config={"responsive": True, "displaylogo": False})


def table(df, **kwargs):
    """Show a data frame as a read-only, paginated table."""
    return pn.widgets.Tabulator(
        df, disabled=True, pagination="remote", page_size=20, **kwargs
    )


def create_app(analysis):
    """Build the dashboard; the filters in the sidebar scope every tab."""
    subset = pn.widgets.Select(name="Subset", options=analysis.name_subsets)
    type_data = pn.widgets.Select(name="Data", options=analysis.type_data)
    engine = pn.widgets.Select(name="Engine")
    feature = pn.widgets.Select(name="Feature", options=["all", *FEATURES])
    xaxis = pn.widgets.Select(name="x-axis", options=["cycle", "RUL"])
    color = pn.widgets.Select(name="Color", options=["RUL", "cycle"])
    normalize = pn.widgets.Checkbox(name="Normalize", value=True)

    # the engine value is (subset, type_data, engine id), so a new subset or data
    # type changes it and the figures are drawn once; the engine id is kept if
    # it exists in the new data
    def update_engines(*_):
        df = analysis.load_visualize_df(subset.value, type_data.value)
        ids = [int(e) for e in df["engine"].unique()]
        current = engine.value[2] if engine.value else None
        engine.param.update(
            options={f"Engine {e}": (subset.value, type_data.value, e) for e in ids},
            value=(subset.value, type_data.value, current if current in ids else ids[0]),
        )

    subset.param.watch(update_engines, "value")
    type_data.param.watch(update_engines, "value")
    update_engines()

    def engine_view(engine, feature, normalize, xaxis, color):
        name_subset, type_data, engine = engine
        constant = analysis.constant_features(name_subset, type_data, engine)
        df_engine = analysis.engine_df(name_subset, type_data, engine, normalize)
        return pn.Column(
            plotly_pane(
                analysis.figure_series(
                    name_subset,
                    type_data,
                    engine,
                    feature,
                    normalize,
                    xaxis=xaxis,
                    color=color,
                )
            ),
            pn.pane.Markdown(
                "Features constant over all cycles of this engine: "
                f"{', '.join(constant) or 'none'}"
            ),
            plotly_pane(
                analysis.figure_histogram(
                    name_subset, type_data, engine, feature, normalize
                )
            ),
            pn.pane.Markdown("### Data of the engine"),
            table(df_engine, show_index=False),
        )

    def all_engines_view(engine, feature, normalize, xaxis, color):
        name_subset, type_data, engine = engine
        return plotly_pane(
            analysis.figure_series(
                name_subset,
                type_data,
                engine,
                feature,
                normalize,
                xaxis=xaxis,
                color=color,
                all_engines=True,
            )
        )

    df_file, df_unit = analysis.table_analysis()
    filters = (engine, feature, normalize, xaxis, color)

    # dynamic: only the open tab is rendered in the browser;
    # lazy: a view is computed the first time its tab is opened
    tabs = pn.Tabs(
        ("Engine", pn.panel(pn.bind(engine_view, *filters), lazy=True)),
        ("All engines", pn.panel(pn.bind(all_engines_view, *filters), lazy=True)),
        (
            "Files",
            pn.Column(
                pn.pane.Markdown("### Engines and shape of every file"),
                table(df_file, show_index=False),
                pn.pane.Markdown(
                    "### Cycles per engine (true RUL for the RUL files)"
                ),
                table(df_unit),
            ),
        ),
        dynamic=True,
    )

    return pn.template.FastListTemplate(
        title="CMAPSS data",
        sidebar=[
            subset,
            type_data,
            engine,
            feature,
            xaxis,
            color,
            normalize,
            SIDEBAR_HELP,
        ],
        main=[tabs],
        theme_toggle=False,
    )


def main(argv=None):
    """Serve the dashboard."""
    parser = argparse.ArgumentParser(description="Dashboard of the raw CMAPSS data.")
    parser.add_argument("--port", type=int, default=5006, help="(default: 5006)")
    parser.add_argument(
        "--no_show", action="store_true", help="do not open a browser tab"
    )
    args = parser.parse_args(argv)

    analysis = Analysis()
    pn.serve(
        lambda: create_app(analysis),
        port=args.port,
        show=not args.no_show,
        title="CMAPSS data",
    )


if __name__ == "__main__":
    main()
