
import re
import argparse
from pathlib import Path
from cookiecutter.main import cookiecutter


ROOT_DIR = Path(__file__).resolve().parents[1]
TEMPLATE_DIR = ROOT_DIR / "templates"
PROJECTS_DIR = ROOT_DIR / "projects" / "machine-learning"


def normalize_name(name):
    return re.sub(r"[^A-Za-z0-9]+", "_", name).strip("_")


def get_project_number():
    PROJECTS_DIR.mkdir(parents=True, exist_ok=True)

    numbers = []

    for folder in PROJECTS_DIR.iterdir():
        if folder.is_dir():
            match = re.match(r"^(\d+)_", folder.name)

            if match:
                numbers.append(int(match.group(1)))

    return max(numbers, default=0) + 1


def create_project(category, project_name, project_type):

    template_dir = TEMPLATE_DIR / category

    if not template_dir.exists():
        raise FileNotFoundError(
            f"Template tidak ditemukan: {template_dir}"
        )

    project_number = get_project_number()

    project_title = (
        f"{project_name.strip()} {project_type.replace('-', ' ').title()}"
    )

    project_folder_name = (
        f"{project_number:02d}_"
        f"{normalize_name(project_name)}_"
        f"{normalize_name(project_type).title()}"
    )

    extra_context = {
        "project_number": f"{project_number:02d}",
        "project_name": project_name.strip(),
        "project_type": project_type.replace("-", " ").title(),
        "project_title": project_title,
        "project_folder_name": project_folder_name
    }

    cookiecutter(
        template=str(template_dir),
        output_dir=str(PROJECTS_DIR),
        no_input=True,
        extra_context=extra_context
    )

    print(f"\nProject berhasil dibuat!")
    print(f"Nama project : {project_title}")
    print(f"Folder       : {project_folder_name}")
    print(f"Lokasi       : {PROJECTS_DIR / project_folder_name}")


if __name__ == "__main__":

    parser = argparse.ArgumentParser(
        description="AI Engineering Lab Project Generator"
    )

    parser.add_argument(
        "category",
        help="Jenis template, contoh: machine-learning"
    )

    parser.add_argument(
        "project_name",
        help="Nama utama project"
    )

    parser.add_argument(
        "project_type",
        help="Jenis project, contoh: classification atau regression"
    )

    args = parser.parse_args()

    create_project(
        category=args.category,
        project_name=args.project_name,
        project_type=args.project_type
    )
