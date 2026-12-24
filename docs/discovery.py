"""Page descriptions, canonical addresses, structured data, sitemap and llms.txt."""

import json
from pathlib import Path
from xml.etree import ElementTree as ET

NAME = "selkit"
BASE = "https://jlsteenwyk.com/selkit/"
REPO = "https://github.com/JLSteenwyk/selkit"
IMAGE = "_static/figures/workflow.png"
IMAGE_ALT = "selkit workflow from a codon alignment and tree to model fits, likelihood-ratio tests and results files"
SOFTWARE = {
    "programmingLanguage": "Python",
    "runtimePlatform": "Python 3.11 or newer",
    "license": "https://github.com/JLSteenwyk/selkit/blob/main/LICENSE.md",
    "downloadUrl": "https://pypi.org/project/selkit/",
    "isBasedOn": "https://doi.org/10.1093/molbev/msm088",
}
RESOURCES = [
    ("Source code", "https://github.com/JLSteenwyk/selkit"),
    ("Python package", "https://pypi.org/project/selkit/"),
    ("PAML 4 paper: Yang (2007), Molecular Biology and Evolution", "https://doi.org/10.1093/molbev/msm088"),
]
# Page name: (title, description). Update an entry when its page changes.
PAGES = {
    "index": (
        "selkit — Tests for positive selection in Python",
        "selkit reimplements PAML codeml selection tests in Python. Fit site models to a codon alignment and tree, run likelihood-ratio tests and save the results.",
    ),
    "usage/index": (
        "selkit commands: validate, codeml and rerun",
        "Check a codon alignment and tree, fit codeml models, choose a genetic code or foreground clade, and repeat an analysis from its run.yaml file.",
    ),
    "tutorials/index": (
        "Tutorials for detecting positive selection — selkit",
        "Work through six tutorials on dN/dS, site models, beta models, batch analysis, the branch-site test and the branch test, with data to download.",
    ),
    "tutorials/01_first_run": (
        "Estimate dN/dS with the M0 model — selkit tutorial",
        "Install selkit, validate a 13-taxon HIV envelope alignment and fit the one-ratio M0 model to estimate the average dN/dS (omega) across a gene.",
    ),
    "tutorials/02_detecting_positive_selection": (
        "Test for positive selection: M1a vs M2a — selkit",
        "Compare the M1a and M2a site models with a likelihood-ratio test, then use Bayes Empirical Bayes probabilities to find codons under selection.",
    ),
    "tutorials/03_beta_models_boundary_test": (
        "M7, M8 and M8a models of selection — selkit",
        "Model dN/dS with a beta distribution using M7 and M8, then use the M8a boundary test to check whether a selected class really exceeds omega = 1.",
    ),
    "tutorials/04_library_workflow": (
        "Test many genes for selection in Python — selkit",
        "Loop over hundreds of genes with the selkit Python library, collect structured results and set the vertebrate mitochondrial genetic code.",
    ),
    "tutorials/05_branch_site_test": (
        "Branch-site test for positive selection — selkit",
        "Test whether a chosen lineage experienced positive selection at some codons, using Model A and a primate lysozyme alignment with a labeled clade.",
    ),
    "tutorials/06_branch_test": (
        "Branch test for lineage-specific dN/dS — selkit",
        "Compare dN/dS on a foreground lineage with the rest of the tree, using the two-ratios model, primate lysozyme data and two likelihood-ratio tests.",
    ),
    "api/index": (
        "selkit Python API reference",
        "Call codeml_site_models from Python, then read model fits, likelihood-ratio tests and per-site probabilities from the RunResult object.",
    ),
    "validation/index": (
        "How selkit is checked against PAML codeml",
        "See how selkit log-likelihoods are compared with PAML 4.10.10 on two HIV envelope alignments, and which kinds of error the tests can miss.",
    ),
    "faq/index": (
        "selkit FAQ — PAML agreement, inputs and models",
        "Does selkit match PAML? Which alignment formats work? How do you label a foreground clade? Find answers about inputs, models and statistics.",
    ),
    "about/index": (
        "About selkit — Design and developers",
        "Learn why selkit reimplements PAML's codon-model selection tests as a Python library, how it is organized and who develops it.",
    ),
    "change_log/index": (
        "selkit release notes",
        "Follow changes to selkit site, branch and branch-site models, Bayes Empirical Bayes estimates, command names and agreement with PAML.",
    ),
    "other_software/index": (
        "Tools for a selection analysis pipeline — selkit",
        "Pair selkit with ClipKIT for alignment trimming, OrthoSNAP or orthofisher for orthologs, and PhyKIT or BioKIT for sequence and tree statistics.",
    ),
}

def url(name):
    """Return the public address of a page, without index.html."""
    if name == "index" or name.endswith("/index"):
        return BASE + name.removesuffix("index")
    return BASE + name + ".html"


def software():
    data = {
        "@context": "https://schema.org",
        "@type": ["SoftwareApplication", "SoftwareSourceCode"],
        "@id": BASE + "#software",
        "name": NAME,
        "url": BASE,
        "description": PAGES["index"][1],
        "applicationCategory": "ScienceApplication",
        "codeRepository": REPO,
        "isAccessibleForFree": True,
        "maintainer": {
            "@type": "Person",
            "@id": "https://jlsteenwyk.com/#person",
            "name": "Jacob L. Steenwyk",
            "url": "https://jlsteenwyk.com/",
        },
    }
    data.update(SOFTWARE)
    if IMAGE:
        data["image"] = BASE + IMAGE
    return data


def page_context(app, name, template, context, doctree):
    if name not in app.env.found_docs:
        return
    fallback = f"{context.get('title', NAME)} — {NAME}"
    heading, description = PAGES.get(name, (fallback, ""))
    data = software()
    if name != "index":
        data = {
            "@context": "https://schema.org",
            "@type": "TechArticle",
            "headline": heading,
            "description": description,
            "url": url(name),
            "inLanguage": "en",
            "about": {"@id": data["@id"], "name": NAME, "url": BASE},
            "isPartOf": {"@type": "WebSite", "name": NAME + " documentation", "url": BASE},
        }
    context.update(
        pageurl=url(name), heading=heading, summary=description, structured=data,
        social_image=BASE + IMAGE if IMAGE else "", social_image_alt=IMAGE_ALT,
    )


def write_indexes(app, exception):
    if exception or app.builder.name != "html":
        return
    out = Path(app.outdir)
    # The custom domain belongs to the main website. Sphinx would claim it here.
    (out / "CNAME").unlink(missing_ok=True)
    names = [name for name in PAGES if name in app.env.found_docs]
    names += sorted(app.env.found_docs - PAGES.keys())
    root = ET.Element("urlset", xmlns="http://www.sitemaps.org/schemas/sitemap/0.9")
    lines = [f"# {NAME}", "", "> " + PAGES["index"][1], "", "## Documentation", ""]
    for name in names:
        ET.SubElement(ET.SubElement(root, "url"), "loc").text = url(name)
        title, description = PAGES.get(name, (name, ""))
        lines.append(f"- [{title}]({url(name)})" + (f": {description}" if description else ""))
    lines += ["", "## Software and citation", ""]
    lines += [f"- [{label}]({link})" for label, link in RESOURCES]
    lines.append(f"- [Software metadata]({BASE}software.jsonld)")
    ET.ElementTree(root).write(out / "sitemap.xml", encoding="utf-8", xml_declaration=True)
    (out / "llms.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
    (out / "software.jsonld").write_text(json.dumps(software(), indent=2) + "\n", encoding="utf-8")


def setup(app):
    app.connect("html-page-context", page_context)
    app.connect("build-finished", write_indexes)
    return {"parallel_read_safe": True, "parallel_write_safe": True}
