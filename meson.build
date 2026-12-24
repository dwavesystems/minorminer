project(
    'minorminer',
    'c', 'cpp', 'cython',
    default_options: [
        'cpp_std=c++23',
        'buildtype=release',
        'b_ndebug=if-release',  # add -DNDEBUG when building for "release", which we do by default
        'b_vscrt=mt',  # statically link the MSVC runtime (/MT), so the wheels don't need its DLLs
        'optimization=3',
        'warning_level=1',  # equivalent to -Wall
    ],
    meson_version: '>= 1.10.0',
    # The version lives in minorminer/__init__.py; _version.py prints it.
    version: run_command(
        ['minorminer/_build/_version.py'],
        capture: true,
        check: true,
    ).stdout(),
)

py = import('python').find_installation(pure: false)

c = meson.get_compiler('c')
cpp = meson.get_compiler('cpp')

add_project_arguments(
    cpp.get_supported_arguments('-fomit-frame-pointer'),
    language: 'cpp',
)
add_project_arguments(c.get_supported_arguments('-fno-strict-overflow'), language: 'c')
add_project_arguments(cpp.get_supported_arguments('-fno-strict-overflow'), language: 'cpp')
if get_option('buildtype') == 'release'
    add_project_arguments(cpp.get_supported_arguments('-Ofast', '-g1'), language: 'cpp')
endif

threads_dep = dependency('threads')

minorminer_args = cpp.get_supported_arguments('-fno-rtti')
if get_option('buildtype') == 'debug'
    minorminer_args += '-DCPPDEBUG'
endif
if get_option('safe-coords')
    minorminer_args += '-DSAFE_COORDS'
endif
minorminer_dep = declare_dependency(
    # The .pxi files include minorminer's headers relative to minorminer/ ("../include/...",
    # "src/..."), but meson writes the generated C++ to the build directory, so minorminer/ is on
    # the include path.
    include_directories: ['minorminer/'],
    compile_args: minorminer_args,
    dependencies: [threads_dep],
)

# The Glasgow Subgraph Solver (a git submodule), compiled into the subgraph extension.
# is_system gives -isystem on gcc/clang, so warnings from its headers are not reported there.
glasgow_dep = declare_dependency(
    include_directories: [
        # not a system directory, so it is searched first and its headers replace Glasgow's
        include_directories('external/glasgow-overrides/'),
        include_directories(
            'external/',
            'external/glasgow-subgraph-solver/',
            is_system: true,
        ),
    ],
    # this is a subset of the total source files, so we can't just use all of them
    sources: files(
        'external/glasgow-subgraph-solver/gss/clique.cc',
        'external/glasgow-subgraph-solver/gss/configuration.cc',
        'external/glasgow-subgraph-solver/gss/homomorphism.cc',
        'external/glasgow-subgraph-solver/gss/innards/proof.cc',
        'external/glasgow-subgraph-solver/gss/restarts.cc',
        'external/glasgow-subgraph-solver/gss/sip_decomposer.cc',
        'external/glasgow-subgraph-solver/gss/timeout.cc',
        'external/glasgow-subgraph-solver/gss/innards/cheap_all_different.cc',
        'external/glasgow-subgraph-solver/gss/innards/clique_size_constraints.cc',
        'external/glasgow-subgraph-solver/gss/innards/filter_activations.cc',
        'external/glasgow-subgraph-solver/gss/innards/graph_traits.cc',
        'external/glasgow-subgraph-solver/gss/innards/homomorphism_domain.cc',
        'external/glasgow-subgraph-solver/gss/innards/homomorphism_model.cc',
        'external/glasgow-subgraph-solver/gss/innards/homomorphism_proofs.cc',
        'external/glasgow-subgraph-solver/gss/innards/homomorphism_searcher.cc',
        'external/glasgow-subgraph-solver/gss/innards/homomorphism_traits.cc',
        'external/glasgow-subgraph-solver/gss/innards/supplemental_graphs.cc',
        'external/glasgow-subgraph-solver/gss/innards/svo_bitset.cc',
        'external/glasgow-subgraph-solver/gss/innards/thread_utils.cc',
        'external/glasgow-subgraph-solver/gss/innards/watches.cc',
        'external/glasgow-subgraph-solver/gss/formats/input_graph.cc',
        'external/glasgow-subgraph-solver/gss/formats/graph_file_error.cc',
    ),
    dependencies: [threads_dep],
)

cpp_extension_kwargs = {
    'install': true,
    'override_options': ['cython_language=cpp'],
    'subdir': 'minorminer/',
}

py.extension_module(
    '_minorminer',
    'minorminer/_minorminer.pyx',
    dependencies: [minorminer_dep],
    kwargs: cpp_extension_kwargs,
)
py.extension_module(
    'busclique',
    'minorminer/busclique.pyx',
    dependencies: [minorminer_dep],
    kwargs: cpp_extension_kwargs,
)
py.extension_module(
    'subgraph',
    'minorminer/subgraph.pyx',
    dependencies: [glasgow_dep],
    kwargs: cpp_extension_kwargs,
)

# rpack is C, not C++
py.extension_module(
    '_core',
    ['minorminer/_extern/rpack/_core.pyx', 'minorminer/_extern/rpack/src/rpackcore.c'],
    include_directories: ['minorminer/_extern/rpack/include/'],
    install: true,
    subdir: 'minorminer/_extern/rpack/',
)

install_subdir('minorminer', install_dir: py.get_install_dir(pure: false))
