//------------------------------------------------------------------------------
///  @file cyl_bessel_j_test.cpp
///  @brief Tests for the cyl_bessel_j.
//------------------------------------------------------------------------------

//  Turn on asserts even in release builds.
#ifdef NDEBUG
#undef NDEBUG
#endif

#include <cassert>
#include <vector>
#include <iostream>
#include <limits>

#include <netcdf.h>

#include "../graph_framework/graph_framework.hpp"

//------------------------------------------------------------------------------
///  @brief 2D array.
///
///  @tparam T Base type of the calculation.
//------------------------------------------------------------------------------
template<std::floating_point T> class buffer : public std::vector<T> {
private:
///  Number of rows.
    const size_t rows;

public:
//------------------------------------------------------------------------------
///  @brief Construct a 2D array.
///
///  @param[in] rows Number of rows.
///  @param[in] cols Number of cols.
//------------------------------------------------------------------------------
    buffer(const size_t rows, const size_t cols) :
    rows(rows), std::vector<T> (rows*cols) {}

#ifdef __cpp_multidimensional_subscript
//------------------------------------------------------------------------------
///  @brief Index into a 2D array.
///
///  @param[in] i Row index.
///  @param[in] j Column index.
//------------------------------------------------------------------------------
    T operator[](const size_t i, const size_t j) const {
        return (*this)[i*rows + j];
    }
#endif
};

//------------------------------------------------------------------------------
///  @brief Check values.
///
///  @param[in] received  Received value.
///  @param[in] expected  Expected gold data.
///  @param[in] tolerance Test tolerance.
//------------------------------------------------------------------------------
void check(const double received, const double expected,
           const double tolerance) {
    const double test = std::abs(received - expected)/(expected ? expected : 1);
    assert(test*test < tolerance && "Test outside of tolerance.");
}

//------------------------------------------------------------------------------
///  @brief Tests of the cyl_bessel_j
///
///  @param[in] tolerance Test tolerance.
//------------------------------------------------------------------------------
void test_cyl_bessel_j(const double tolerance) {
    int ncid;
    nc_open(CYL_BESSEL_J_FILE, NC_NOWRITE, &ncid);

    int dimid;
    size_t norder;
    nc_inq_dimid(ncid, "norder", &dimid);
    nc_inq_dimlen(ncid, dimid, &norder);

    size_t nargs;
    nc_inq_dimid(ncid, "nargs", &dimid);
    nc_inq_dimlen(ncid, dimid, &nargs);

    std::vector<long> order_buffer(norder);
    std::vector<double> args_buffer(nargs);
    buffer<double> result_buffer(nargs, norder);

    int varid;
    nc_inq_varid(ncid, "order", &varid);
    nc_get_var(ncid, varid, order_buffer.data());

    nc_inq_varid(ncid, "args", &varid);
    nc_get_var(ncid, varid, args_buffer.data());

    nc_inq_varid(ncid, "result", &varid);
    nc_get_var(ncid, varid, result_buffer.data());

    for (size_t i = 0; i < norder; i++) {
        for (size_t j = 0; j < nargs; j++) {
            check(CYL_BESSEL_J(order_buffer[i],
                               args_buffer[j]),
#ifdef __cpp_multidimensional_subscript
                  result_buffer[i,j],
#else
                  result_buffer[i*nargs + j],
#endif
                  tolerance);
        }
    }
}

//------------------------------------------------------------------------------
///  @brief Tests of the cyl_bessel_j on device.
///
///  @param[in] tolerance Test tolerance.
//------------------------------------------------------------------------------
template<std::floating_point T>
void test_device_cyl_bessel_j(const T tolerance) {
    int ncid;
    nc_open(CYL_BESSEL_J_FILE, NC_NOWRITE, &ncid);

    int dimid;
    size_t norder;
    nc_inq_dimid(ncid, "norder", &dimid);
    nc_inq_dimlen(ncid, dimid, &norder);

    size_t nargs;
    nc_inq_dimid(ncid, "nargs", &dimid);
    nc_inq_dimlen(ncid, dimid, &nargs);

    std::vector<long> order_buffer(norder);
    std::vector<double> args_buffer(nargs);
    buffer<double> result_buffer(nargs, norder);

    int varid;
    nc_inq_varid(ncid, "order", &varid);
    nc_get_var(ncid, varid, order_buffer.data());

    nc_inq_varid(ncid, "args", &varid);
    nc_get_var(ncid, varid, args_buffer.data());

    nc_inq_varid(ncid, "result", &varid);
    nc_get_var(ncid, varid, result_buffer.data());

    auto nu = graph::variable<T> (norder*nargs, "");
    auto x = graph::variable<T> (norder*nargs, "");
    auto expected = graph::variable<T> (norder*nargs, "");

    auto bessel = graph::cyl_bessel_j(nu, x);

    auto test = bessel - expected;
    auto result = test*test <= tolerance;

    backend::buffer<T> nu_buffer(norder*nargs);
    backend::buffer<T> x_buffer(norder*nargs);
    backend::buffer<T> r_buffer(norder*nargs);

    for (size_t i = 0; i < norder; i++) {
        for (size_t j = 0; j < nargs; j++) {
            nu_buffer[i*nargs + j] = order_buffer[i];
            x_buffer[i*nargs + j] = args_buffer[j];
#ifdef __cpp_multidimensional_subscript
            r_buffer[i*nargs + j] = result_buffer[i, j];
#else
            r_buffer[i*nargs + j] = result_buffer[i*nargs + j];
#endif
        }
    }

    nu->set(nu_buffer);
    x->set(x_buffer);
    expected->set(r_buffer);

    workflow::manager<T> work(0);
    work.add_item({
        graph::variable_cast(nu),
        graph::variable_cast(x),
        graph::variable_cast(expected)
    }, {
        result
    }, {}, {}, NULL, "bessel_test_kernel", norder*nargs);
    work.compile();
    work.run();
    for (size_t i = 0, ie = norder*nargs; i < ie; i++) {
        assert(work.check_value(i, result) && "Test out of tolerance range.");
    }
}

//------------------------------------------------------------------------------
///  @brief Main program of the test.
///
///  @param[in] argc Number of commandline arguments.
///  @param[in] argv Array of commandline arguments.
//------------------------------------------------------------------------------
int main(int argc, const char * argv[]) {
    START_GPU
    (void)argc;
    (void)argv;
    test_cyl_bessel_j(9.4E-18);
    test_device_cyl_bessel_j<float> (1.9E-8);
    test_device_cyl_bessel_j<double> (1.2E-25);
    END_GPU
}
