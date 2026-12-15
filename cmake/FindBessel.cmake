#[==[
Provides the following variables:

  * `Bessel::Bessel`: A target to use with `target_link_libraries`.
#]==]

include (CheckCXXSourceCompiles)

check_cxx_source_compiles ("
#include <cmath>

int main(int argc, const char * argv[]) {
    std::cyl_bessel_j(0.0,0.0);
    return 0;
}
" HAS_BESSEL)

add_library (Bessel INTERFACE)


target_compile_definitions (Bessel

                            INTERFACE

                            $<$<BOOL:${HAS_BESSEL}>:HAS_STD_BESSEL>
                            $<$<BOOL:${HAS_BESSEL}>:CYL_BESSEL_J=std::cyl_bessel_j>
                            $<$<NOT:$<BOOL:${HAS_BESSEL}>>:CYL_BESSEL_J=special::cyl_bessel_j>
)

add_library (Bessel::Bessel ALIAS Bessel)
