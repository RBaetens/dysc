# dysc

!!! This package is under development and there is no stable release yet !!!

This package provides tools to analyze, simulate and design **dy**namical **s**ystems and **c**ontrol. It also offers a number of machine learning models inspired by established algorithms from control theory.

## For developers

### Development environment

Run the following command for a quick setup of the required develoment environment:

```bash
source setup_env.sh
```

Or create your virtual environment the way you like based on the contents of `dev_requirements.txt`.

### Documentation

The documentation on the GitHub Page https://rbaetens.github.io/dysc/ is automatically updated on push (see .github\workflows\docs.yml). It is generated from doc-strings using `pdoc` and an adapted template (see docs_template\module.html.jinja2), so please provide informative doc-strings formatted in markdown for any contributions. You can check if your doc-strings compile into proper documentation using the following command:

```bash
source preview_docs.sh
```