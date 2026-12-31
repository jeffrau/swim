#include "bubbles.hpp"
#include "solver_profile.hpp"
#include "two_magnon.hpp"
#include <limits>
namespace {
using Momentum = tuple<int, int, int>;

vector<Momentum> read_momenta(const string &file)
{
  std::ifstream input(file);
  if (!input)
    throw std::runtime_error("Cannot open momentum path " + file);
  vector<Momentum> points;
  string line;
  int number = 0;
  while (std::getline(input, line))
  {
    ++number;
    std::istringstream row(line.substr(0, line.find('#')));
    row >> std::ws;
    if (row.eof())
      continue;
    int i, j, l;
    string extra;
    if (!(row >> i >> j >> l) || (row >> extra))
      throw std::runtime_error(file + " line " + to_string(number) +
                               " requires three integer momentum indices");
    points.emplace_back(i, j, l);
  }
  if (input.bad() || points.empty())
    throw std::runtime_error("Unreadable or empty momentum path " + file);
  return points;
}
} // namespace

namespace {
double read_temperature(const map<string, string> &args) {
  const auto entry = args.find("temperature");
  if (entry == args.end())
    return 0.;
  double tau;
  std::istringstream input(entry->second);
  if (!(input >> tau) || !input.eof() || !(tau >= 0. && std::isfinite(tau)))
    throw std::invalid_argument("Temperature must be a finite nonnegative energy.");
  return tau;
}

bool read_window(const map<string, string> &args) {
  const auto mode = args.find("broadening");
  if (mode == args.end() || mode->second == "legacy") return false;
  if (mode->second != "window")
    throw std::invalid_argument("Use -broadening legacy or -broadening window.");
  return true;
}

bool read_classical(const map<string, string> &args, double temperature) {
  const auto mode = args.find("statistics");
  if (mode == args.end() || mode->second == "quantum") return false;
  if (mode->second != "classical")
    throw std::invalid_argument("Use -statistics quantum or -statistics classical.");
  if (temperature == 0.)
    throw std::invalid_argument("Classical spin waves require a positive temperature.");
  return true;
}
} // namespace

void standard_run(spin_model<mat3, vec3> &model,
                  vector<vec3> order0,
                  int l1, int l2, int l3,
                  map<string, string> args)
{
  // Unknown flags would otherwise turn an old command into a bare calculation.
  if (args.count("scen") || args.count("scpole"))
  {
    std::cerr << "The -scen and -scpole iterations have been retired." << endl;
    std::exit(EXIT_FAILURE);
  }
  if (args.count("scinf") && args.count("sc0"))
  {
    std::cerr << "Choose at most one of -scinf and -sc0." << endl;
    std::exit(EXIT_FAILURE);
  }

  // Let clients plan exact reciprocal grids before allocating solver tables.
  if (args.count("describe"))
  {
    auto info = output_model(model);
    info["dim"] = format_value(model.cell.dim);
    info["units"] = format_value(model.cell.units);
    info["order"] = format_vector(order0);
#ifdef SW_CUDA
    info["cuda"] = "true";
#else
    info["cuda"] = "false";
#endif
    cout << "# model " << json_output(info) << endl;
    return;
  }
  // Preserve each driver's defaults unless explicitly overridden.
  l1 = parse_arg<int>(args, "l1", l1);
  l2 = parse_arg<int>(args, "l2", l2);
  l3 = parse_arg<int>(args, "l3", l3);
  if (l1 <= 0 || l2 <= 0 || l3 <= 0 || l1 > std::numeric_limits<int>::max() / l2 / l3)
  {
    std::cerr << "Invalid momentum grid dimensions" << endl;
    std::exit(EXIT_FAILURE);
  }

  auto start = std::chrono::system_clock::now();
  std::time_t start_time = std::chrono::system_clock::to_time_t(start);

  cout << "################################################################################" << endl;
  cout << "# Starting run at " << std::ctime(&start_time);

  const double S = parse_arg<double>(args, "S", 0.5);

  const double del = parse_arg<double>(args, "del", 1e-3);

  const double pinning_field = parse_arg<double>(args, "pinning", 0.0);

  const bool prep = parse_arg<bool>(args, "prep");
  const bool ansatz = parse_arg<bool>(args, "ansatz");

  const bool scinf = parse_arg<bool>(args, "scinf");
  const bool sc0 = parse_arg<bool>(args, "sc0");

  const bool linear = parse_arg<bool>(args, "linear");
  const double temperature = read_temperature(args);
  const bool classical = read_classical(args, temperature);
  if (temperature > 0. && (scinf || sc0))
    throw std::invalid_argument("The -scinf and -sc0 iterations require zero temperature.");

  const bool path = args.count("path") != 0;
  vector<Momentum> points;
  if (path)
  {
    try
    {
      if (prep || linear || args.count("q1") || args.count("q2") || args.count("q3"))
        throw std::invalid_argument("Use -path for a prepared nonlinear query without -q1, -q2 or -q3");
      points = read_momenta(args.at("path"));
    }
    catch (const std::exception &e)
    {
      std::cerr << e.what() << endl;
      std::exit(EXIT_FAILURE);
    }
  }
  else
    points.emplace_back(parse_arg<int>(args, "q1", 0),
                        parse_arg<int>(args, "q2", 0),
                        parse_arg<int>(args, "q3", 0));

  if (linear)
  {
    standard_linear_run(model, order0, l1, l2, l3, args);
    return;
  }

  const double mf_mu = parse_arg<double>(args, "mu", 0.0);
  const double mf_lambda = parse_arg<double>(args, "lambda", 0.5);

  const int mf_iter = parse_arg<int>(args, "mf_iter", 1000);
  const double mf_tol = parse_arg<double>(args, "mf_tol", 1e-8);

  const int order_iter = parse_arg<int>(args, "order_iter", 1e6);
  const double order_tol = parse_arg<double>(args, "order_tol", 1e-14);

  const bool ew_dipolar = parse_arg<bool>(args, "dipolar");
  // Preserve the legacy manifest value when dipoles are disabled.
  const double ew_lambda = parse_arg<double>(args, "ew_lambda", ew_dipolar
      ? ewald_splitting(model.cell) : sqrt(pi / std::abs(model.cell.volume())));
  const int ew_cutoff = parse_arg<int>(args, "ew_cutoff", 8);

  const int nq1 = parse_arg<int>(args, "nq1", 0);
  const int nq2 = parse_arg<int>(args, "nq2", 0);
  const int nq3 = parse_arg<int>(args, "nq3", 0);

  const string output_prefix = parse_arg<string>(args, "prefix", "output");
  const string common = parse_arg<string>(args, "common", "output");

  const string file_order = common + "-order.data";
  const string file_mf = common + "-mf.data";
  const string file_Js = common + "-exchanges.data";

  int num_threads = parse_arg<int>(args, "threads", 1);
  if (num_threads <= 0)
  {
    num_threads = std::thread::hardware_concurrency();
  }

  vector<vec3> order;
  spin_waves sw;
  if (prep)
  {
    cout << "################################################################################" << endl;
    if (ansatz)
    {
      cout << "# Classical ground state from ansatz." << endl;
      order = order0;
      for (int is = 0; is < order.size(); is++)
      {
        const vec3 v = chop(order[is]);
        cout << "# order[" << is << "] = (";
        cout << v.x() << ",";
        cout << v.y() << ",";
        cout << v.z() << ")";
        cout << endl;
      }
    }
    else
    {
      cout << "# Finding classical ground state ... " << endl;
      order = find_order_seed(model, order0, S, order_tol, order_iter, ew_dipolar, ew_lambda, ew_cutoff);
      cout << "# ... done" << endl;
    }
    sw = spin_waves(S, model, order);
    cout << "################################################################################" << endl;
  }
  else
  {
    cout << "################################################################################" << endl;
    cout << "# Reading classical ground state ... " << endl;
    vector<mat3> frames = read_frames(file_order);
    cout << "# ... done. Order read from in: " << endl;
    cout << "# --- [" << file_order << "]" << endl;
    cout << "# ... done #" << endl;
    sw = spin_waves(S, model, frames);
  }

  sw.num_threads = num_threads;
  sw.classical = classical;
  sw.observation_window = read_window(args);
  sw.refine_green = parse_arg<bool>(args, "refine_green");
  const auto mode = parse_arg<string>(args, "diagrams", "auto");
  bubbles::apply_bond_identities(sw, mode);
  sw.ew_dipolar = ew_dipolar;
  if (ew_dipolar)
  {
    sw.enable_dipolar(ew_lambda, ew_cutoff);
  }

  const vec3 approach = (nq1 == 0 && nq2 == 0 && nq3 == 0 ? vec3(0, 0, 0) : sw.get_q(nq1, nq2, nq3, l1, l2, l3).normalized());

  const int ns = model.cell.sites.size();

  for (int is = 0; is < sw.ns; is++)
  {
    sw.local_fields[is] += pinning_field * vec3(0, 1, 0);
  }

  if (prep)
  {
    cout << "################################################################################" << endl;
    cout << "# Writing classical ground state ... " << endl;
    write_order(sw.ez, sw.ep, file_order);
    cout << "# ... done. Order written in: " << endl;
    cout << "# --- [" << file_order << "]" << endl;
    cout << "# ... done #" << endl;
    cout << "################################################################################" << endl;
    if (scinf)
    {
      cout << "# Self-consistent calculation (scinf) starting ... " << endl;
      sw.self_consistent_mean_field_scinf(mf_mu, mf_lambda,
                                          mf_tol, mf_iter,
                                          l1, l2, l3);
      cout << "# ... done #" << endl;
    }
    else if (sc0)
    {
      cout << "# Self-consistent calculation (sc0) starting ... " << endl;
      sw.self_consistent_mean_field_sc0(mf_mu, mf_lambda,
                                        mf_tol, mf_iter,
                                        l1, l2, l3);
      cout << "# ... done #" << endl;
    }
    else
    {
      cout << "# Non-self-consistent calculation. " << endl;
      cout << "# Solving free problem ... ";
      cout.flush();
      sw.tabulate(l1, l2, l3);
      cout << " done #" << endl;
    }
    sw.write_self_consistent_mean_field(file_mf);
    cout << "# Mean-field written in:" << endl;
    cout << "# --- [" << file_mf << "]" << endl;
    cout << "# ... done #" << endl;
    sw.write_Js(file_Js);
    cout << "# Exchanges written in:" << endl;
    cout << "# --- [" << file_Js << "]" << endl;
    cout << "# ... done #" << endl;
    auto end = std::chrono::system_clock::now();
    std::time_t end_time = std::chrono::system_clock::to_time_t(end);
    std::chrono::duration<double> elapsed_seconds = end - start;
    cout << "# Ending run at " << std::ctime(&end_time);
    cout << "# Total run time = " << elapsed_seconds.count() << " [s]" << endl;
    cout << "################################################################################" << endl;
    return;
  }
  else
  {
    cout << "################################################################################" << endl;
    cout << "# Reading self-consistent mean-field and exchanges from: " << endl;
    cout << "# --- [" << file_Js << "]" << endl;
    cout << "# --- [" << file_mf << "]" << endl;
    cout << "# ... done (possibly empty) #" << endl;
    cout << "# Solving free problem ... ";
    cout.flush();
    sw.read_self_consistent_mean_field(l1, l2, l3, file_Js, file_mf, approach);
    cout << " done #" << endl;
    cout << "################################################################################" << endl;
  }

  double en_max = 0;
  for (int ik = 0; ik < sw.nk; ik++)
  {
    for (int alpha = 0; alpha < ns; alpha++)
    {
      const double en_curr = sw.tE[ik][alpha];
      if (en_curr > en_max)
      {
        en_max = en_curr;
      }
    }
  }

  const int nw = parse_arg<int>(args, "nw", 1024);
  const double wmin = parse_arg<double>(args, "wmin", 0.0);
  const double wmax = parse_arg<double>(args, "wmax", 2.05 * en_max);
  const int supersample = parse_arg<int>(args, "supersample", 2);

  const vector<double> ws = linspace(wmin, wmax, nw);
  const int nw_raw = std::max((int)round((wmax - wmin) / del * supersample), nw);
  const vector<double> ws_raw = linspace(wmin, wmax, nw_raw);

  cout << "# Computing one- and two-boson expectations ...";
  cout.flush();
  solver_profile::Timer setup;
  const auto diagrams = bubbles::select_diagrams(sw, temperature, mode);
  bubbles::Batch batch(sw, temperature, diagrams);
  setup.split("setup.batch");
  const auto &one = batch.one;
  const auto &Gamma = batch.density;
  const auto &Delta = batch.pair;
  cout << " done #" << endl;

  for (size_t index = 0; index < points.size(); ++index)
  {
    const auto point_start = std::chrono::steady_clock::now();
    if (path)
    {
      start = std::chrono::system_clock::now();
      start_time = std::chrono::system_clock::to_time_t(start);
    }
    const auto [iq1, iq2, iq3] = points[index];
    const string prefix = path ? output_prefix + "-" + to_string(index) : output_prefix;
    const string file_manifest = prefix + "-manifest.data";

    const string file_sf_trs_trs = prefix + "-sf-trs-trs.data";
    const string file_sf_lng_lng = prefix + "-sf-lng-lng.data";
    const string file_sf_trs_lng = prefix + "-sf-trs-lng.data";

    const string file_dos_en2 = prefix + "-dos-en2.data";

    const vec3 q = sw.get_q(iq1, iq2, iq3);
    const int iq = indr(iq1, iq2, iq3, l1, l2, l3);

    const vector<double> en0 = sw.tE[iq];

    cout << "# Wave-vector q = 2*pi*(";
    cout << q.x() / (2.0 * pi) << ",";
    cout << q.y() / (2.0 * pi) << ",";
    cout << q.z() / (2.0 * pi) << ")" << endl;
    cout << "# Approach vector nq = (";
    cout << approach.x() << ",";
    cout << approach.y() << ",";
    cout << approach.z() << ")" << endl;

    cout << "# Computing two-magnon edges and density of states ...";
    cout.flush();
    solver_profile::Timer profile;
#ifdef SW_CUDA
    // The on-shell frequencies use the same linewidth as the spectrum.
    // Build its reusable expansion before doing four short queries.
    if (diagrams != bubbles::diagram_set::vacuum) {
      auto &device = batch.device(iq);
      profile.split("point.device_pairs");
      device.prepare_sweep(ws_raw.size(), del);
    }
#else
    batch.prepare_sweep(iq, ws_raw.size(), del);
#endif
    profile.split("point.prepare_sweep");
    const auto stats = bubbles::two_magnon_stats<true, true>(sw, iq, ws);
    const double en2_min = stats.minimum, en2_max = stats.maximum;
    const auto &dos_en2 = stats.dos;
    profile.split("point.edges_and_dos");
    cout << " done #" << endl;
    cout << "# Computing quasi-normal modes ...";
    cout.flush();
    const vector<complex> qnm = batch.shifts(iq, del);
    profile.split("point.shifts");

    vector<double> sigma_re(qnm.size()), sigma_im(qnm.size());
    for (int is = 0; is < qnm.size(); is++)
    {
      sigma_re[is] = std::real(qnm[is]);
      sigma_im[is] = std::imag(qnm[is]);
    }
    cout << " done #" << endl;

    cout << "# Computing dynamical structure factor ...";
    cout.flush();
    const auto sf_parts_raw = batch.parts(iq, ws_raw, del, true);
    profile.split("point.spectrum");
    cout << " done #" << endl;

    cout << "# Binning dynamical structure factor ...";
    cout.flush();
    vector<mat> sf_trs_trs(nw), sf_lng_lng(nw), sf_trs_lng(nw);

    std::fill(sf_trs_trs.begin(), sf_trs_trs.end(), mat::Zero(3 * ns, 3 * ns));
    std::fill(sf_lng_lng.begin(), sf_lng_lng.end(), mat::Zero(3 * ns, 3 * ns));
    std::fill(sf_trs_lng.begin(), sf_trs_lng.end(), mat::Zero(3 * ns, 3 * ns));

    for (int iw_raw = 0; iw_raw < nw_raw; iw_raw++)
    {
      const double w_raw = ws_raw[iw_raw];
      const int iw = nw * (w_raw - wmin) / (wmax - wmin);
      if (iw >= 0 && iw < nw)
      {
        sf_trs_trs[iw] += get<0>(sf_parts_raw)[iw_raw];
        sf_lng_lng[iw] += get<1>(sf_parts_raw)[iw_raw];
        sf_trs_lng[iw] += get<2>(sf_parts_raw)[iw_raw];
      }
    }
    cout << " done #" << endl;

    profile.split("point.binning");
    cout << "# Writing manifest file ..." << endl;
    map<string, string> output = output_model(model);

    output["S"] = format_value<double>(S);
    if (temperature > 0.)
      output["temperature"] = format_value<double>(temperature);
    if (classical) output["statistics"] = format_value<string>("classical");
    if (sw.observation_window) output["broadening"] = format_value<string>("window");
    if (sw.refine_green) output["refine_green"] = format_value<bool>(true);
    output["order"] = format_vector<vec3>(order);

    output["pinning"] = format_value<double>(pinning_field);
    output["del"] = format_value<double>(del);

    output["l1"] = format_value<int>(l1);
    output["l2"] = format_value<int>(l2);
    output["l3"] = format_value<int>(l3);

    output["iq1"] = format_value<int>(iq1);
    output["iq2"] = format_value<int>(iq2);
    output["iq3"] = format_value<int>(iq3);

    output["q"] = format_value<vec3>(q);

    output["en0"] = format_vector<double>(en0);

    output["en2_min"] = format_value<double>(en2_min);
    output["en2_max"] = format_value<double>(en2_max);

    output["sigma_re"] = format_vector<double>(sigma_re);
    output["sigma_im"] = format_vector<double>(sigma_im);

    output["nw"] = format_value<int>(nw);
    output["wmin"] = format_value<double>(wmin);
    output["wmax"] = format_value<double>(wmax);

    output["one_boson"] = format_vector<complex>(one);
    output["two_boson_normal"] = format_vector<double>(Gamma);
    output["two_boson_anomalous"] = format_vector<complex>(Delta);

    output["ew_dipolar"] = format_value<bool>(ew_dipolar);
    output["ew_lambda"] = format_value<double>(ew_lambda);
    output["ew_cutoff"] = format_value<int>(ew_cutoff);

    output["approach"] = format_value<vec3>(approach);
    output["nq1"] = format_value<int>(nq1);
    output["nq2"] = format_value<int>(nq2);
    output["nq3"] = format_value<int>(nq3);

    output["file_order"] = format_value<string>(file_order);
    output["file_mf"] = format_value<string>(file_mf);
    output["file_dos_en2"] = format_value<string>(file_dos_en2);
    output["file_sf_trs_trs"] = format_value<string>(file_sf_trs_trs);
    output["file_sf_lng_lng"] = format_value<string>(file_sf_lng_lng);
    output["file_sf_trs_lng"] = format_value<string>(file_sf_trs_lng);

    output["file_list"] = format_vector<string>({file_manifest,
                                                 file_dos_en2, file_sf_trs_trs, file_sf_lng_lng, file_sf_trs_lng});

    output["common_file_list"] = format_vector<string>({file_order, file_mf, file_Js});

    auto end = std::chrono::system_clock::now();
    std::time_t end_time = std::chrono::system_clock::to_time_t(end);
    std::chrono::duration<double> elapsed_seconds = end - start;

    output["start_time"] = format_value<string>(chop_end(std::ctime(&start_time)));
    output["end_time"] = format_value<string>(chop_end(std::ctime(&end_time)));
    output["run_time"] = format_value<int>(elapsed_seconds.count());

    std::ofstream output_manifest(file_manifest);
    output_manifest << json_output(output) << endl;
    output_manifest.close();
    cout << "# --- [" << file_manifest << "]" << endl;
    cout << "# ... done #" << endl;

    cout << "# Writing two-magnon density of states file ..." << endl;
    write_dos(dos_en2, file_dos_en2);
    cout << "# --- [" << file_dos_en2 << "]" << endl;
    cout << "# ... done #" << endl;

    cout << "# Writing dynamical structure factor files ..." << endl;
    write_sf(std::move(sf_trs_trs), file_sf_trs_trs);
    cout << "# --- [" << file_sf_trs_trs << "]" << endl;
    write_sf(std::move(sf_lng_lng), file_sf_lng_lng);
    cout << "# --- [" << file_sf_lng_lng << "]" << endl;
    write_sf(std::move(sf_trs_lng), file_sf_trs_lng);
    profile.split("point.output");
    cout << "# --- [" << file_sf_trs_lng << "]" << endl;
    cout << "# ... done #" << endl;

    cout << "# Ending run at " << std::ctime(&end_time);
    cout << "# Total run time = " << elapsed_seconds.count() << " [s]" << endl;
    cout << "################################################################################" << endl;

    if (path)
    {
      const auto elapsed = std::chrono::steady_clock::now() - point_start;
      cout << "# point_ms " << index << " "
           << std::chrono::duration<double, std::milli>(elapsed).count() << endl;
    }
  }
}

void standard_linear_run(spin_model<mat3, vec3> &model,
                         vector<vec3> order0,
                         int l1, int l2, int l3,
                         map<string, string> args)
{

  auto start = std::chrono::system_clock::now();
  std::time_t start_time = std::chrono::system_clock::to_time_t(start);

  cout << "################################################################################" << endl;
  cout << "# Starting run at " << std::ctime(&start_time);

  const double S = parse_arg<double>(args, "S", 0.5);

  const int iq1 = parse_arg<int>(args, "q1", 0);
  const int iq2 = parse_arg<int>(args, "q2", 0);
  const int iq3 = parse_arg<int>(args, "q3", 0);

  const double del = parse_arg<double>(args, "del", 1e-3);

  const double pinning_field = parse_arg<double>(args, "pinning", 0.0);

  const bool prep = parse_arg<bool>(args, "prep");
  const bool ansatz = parse_arg<bool>(args, "ansatz");
  const double temperature = read_temperature(args);
  const bool classical = read_classical(args, temperature);

  const int order_iter = parse_arg<int>(args, "order_iter", 1e6);
  const double order_tol = parse_arg<double>(args, "order_tol", 1e-15);

  const bool ew_dipolar = parse_arg<bool>(args, "dipolar");
  // Preserve the legacy manifest value when dipoles are disabled.
  const double ew_lambda = parse_arg<double>(args, "ew_lambda", ew_dipolar
      ? ewald_splitting(model.cell) : sqrt(pi / std::abs(model.cell.volume())));
  const int ew_cutoff = parse_arg<int>(args, "ew_cutoff", 8);

  const int nq1 = parse_arg<int>(args, "nq1", 0);
  const int nq2 = parse_arg<int>(args, "nq2", 0);
  const int nq3 = parse_arg<int>(args, "nq3", 0);

  const string prefix = parse_arg<string>(args, "prefix", "output");
  const string common = parse_arg<string>(args, "common", "output");

  const string file_order = common + "-order.data";
  const string file_mf = common + "-mf.data";
  const string file_Js = common + "-exchanges.data";

  const string file_manifest = prefix + "-manifest.data";

  const string file_sf_trs_trs = prefix + "-sf-trs-trs.data";
  const string file_sf_lng_lng = prefix + "-sf-lng-lng.data";
  const string file_sf_trs_lng = prefix + "-sf-trs-lng.data";

  const string file_dos_en2 = prefix + "-dos-en2.data";

  int num_threads = parse_arg<int>(args, "threads", 1);
  if (num_threads <= 0)
  {
    num_threads = std::thread::hardware_concurrency();
  }

  vector<vec3> order;
  spin_waves sw;
  if (prep)
  {
    cout << "################################################################################" << endl;
    if (ansatz)
    {
      cout << "# Classical ground state from ansatz." << endl;
      order = order0;
      for (int is = 0; is < order.size(); is++)
      {
        const vec3 v = chop(order[is]);
        cout << "# order[" << is << "] = (";
        cout << v.x() << ",";
        cout << v.y() << ",";
        cout << v.z() << ")";
        cout << endl;
      }
    }
    else
    {
      cout << "# Finding classical ground state ... " << endl;
      order = find_order_seed(model, order0, S, order_tol, order_iter, ew_dipolar, ew_lambda, ew_cutoff);
      cout << "# ... done" << endl;
    }
    std::ofstream out(file_mf, std::ofstream::binary);
    out.close();
    sw = spin_waves(S, model, order);
    cout << "################################################################################" << endl;
  }
  else
  {
    cout << "################################################################################" << endl;
    cout << "# Reading classical ground state ... " << endl;
    vector<mat3> frames = read_frames(file_order);
    cout << "# ... done. Order read from in: " << endl;
    cout << "# --- [" << file_order << "]" << endl;
    cout << "# ... done #" << endl;
    sw = spin_waves(S, model, frames);
  }

  sw.num_threads = num_threads;
  sw.classical = classical;
  sw.observation_window = read_window(args);
  sw.refine_green = parse_arg<bool>(args, "refine_green");
  sw.ew_dipolar = ew_dipolar;
  if (ew_dipolar)
  {
    sw.enable_dipolar(ew_lambda, ew_cutoff);
  }
  const vec3 approach = (nq1 == 0 && nq2 == 0 && nq3 == 0 ? vec3(0, 0, 0) : sw.get_q(nq1, nq2, nq3, l1, l2, l3).normalized());

  const int ns = model.cell.sites.size();

  for (int is = 0; is < sw.ns; is++)
  {
    sw.local_fields[is] += pinning_field * vec3(0, 1, 0);
  }

  if (prep)
  {
    cout << "################################################################################" << endl;
    cout << "# Writing classical ground state ... " << endl;
    write_order(sw.ez, sw.ep, file_order);
    cout << "# ... done. Order written in: " << endl;
    cout << "# --- [" << file_order << "]" << endl;
    cout << "# ... done #" << endl;
    cout << "################################################################################" << endl;
    auto end = std::chrono::system_clock::now();
    std::time_t end_time = std::chrono::system_clock::to_time_t(end);
    std::chrono::duration<double> elapsed_seconds = end - start;
    cout << "# Ending run at " << std::ctime(&end_time);
    cout << "# Total run time = " << elapsed_seconds.count() << " [s]" << endl;
    cout << "################################################################################" << endl;
    return;
  }

  const double f1 = (double)iq1 / (double)l1;
  const double f2 = (double)iq2 / (double)l2;
  const double f3 = (double)iq3 / (double)l3;
  const vec3 q =
      f1 * model.cell.b1 +
      f2 * model.cell.b2 +
      f3 * model.cell.b3;

  const vector<double> en0 = temperature > 0. ? sw.spectrum(q, approach) : sw.spectrum(q);

  const int nw = parse_arg<int>(args, "nw", 1024);
  const double wmin = parse_arg<double>(args, "wmin", 0.0);
  const double wmax = parse_arg<double>(args, "wmax");

  cout << "# Computing one- and two-boson expectations ...";
  cout.flush();

  vector<complex> one(ns);
  vector<double> Gamma(ns);
  vector<complex> Delta(ns);

  std::fill(one.begin(), one.end(), 0.0);
  std::fill(Gamma.begin(), Gamma.end(), 0.0);
  std::fill(Delta.begin(), Delta.end(), 0.0);

  cout << " done #" << endl;

  cout << "# Computing two-magnon edges ...";
  cout.flush();
  const double en2_min = 0.0;
  const double en2_max = 0.0;
  cout << " done #" << endl;

  cout << "# Computing quasi-normal modes ...";
  cout.flush();

  vector<double> sigma_re(ns), sigma_im(ns);
  for (int is = 0; is < ns; is++)
  {
    sigma_re[is] = 0.0;
    sigma_im[is] = 0.0;
  }
  cout << " done #" << endl;

  cout << "# Computing two-magnon density of states ...";
  cout.flush();
  vector<double> dos_en2(nw);
  std::fill(dos_en2.begin(), dos_en2.end(), 0.0);

  cout << " done #" << endl;
  const int supersample = parse_arg<int>(args, "supersample", 2);
  const int nw_raw = std::max((int)round((wmax - wmin) / del * supersample), nw);
  const vector<double> ws_raw = linspace(wmin, wmax, nw_raw);

  cout << "# Computing dynamical structure factor ...";
  cout.flush();

  const auto sf0 = sw.structure_factor0(q, approach, ws_raw, del, temperature);
  cout << " done #" << endl;

  cout << "# Binning dynamical structure factor ...";
  cout.flush();
  // Keep the two zero channel files in the linear checkpoint format.
  vector<mat> sf_trs_trs(nw, mat::Zero(3 * ns, 3 * ns));
  const vector<mat> empty_channel(nw, mat::Zero(3 * ns, 3 * ns));

  for (int iw_raw = 0; iw_raw < nw_raw; iw_raw++)
  {
    const double w_raw = ws_raw[iw_raw];
    const int iw = (int)(nw * (w_raw - wmin) / (wmax - wmin));
    if (iw >= 0 && iw < nw)
      sf_trs_trs[iw] += sf0[iw_raw];
  }
  cout << " done #" << endl;

  cout << "# Writing manifest file ..." << endl;
  map<string, string> output = output_model(model);

  output["S"] = format_value<double>(S);
  if (temperature > 0.)
    output["temperature"] = format_value<double>(temperature);
  if (classical) output["statistics"] = format_value<string>("classical");
  if (sw.observation_window) output["broadening"] = format_value<string>("window");
  if (sw.refine_green) output["refine_green"] = format_value<bool>(true);
  output["order"] = format_vector<vec3>(order);

  output["pinning"] = format_value<double>(pinning_field);
  output["del"] = format_value<double>(del);

  output["l1"] = format_value<int>(l1);
  output["l2"] = format_value<int>(l2);
  output["l3"] = format_value<int>(l3);

  output["iq1"] = format_value<int>(iq1);
  output["iq2"] = format_value<int>(iq2);
  output["iq3"] = format_value<int>(iq3);

  output["q"] = format_value<vec3>(q);

  output["en0"] = format_vector<double>(en0);

  output["en2_min"] = format_value<double>(en2_min);
  output["en2_max"] = format_value<double>(en2_max);

  output["sigma_re"] = format_vector<double>(sigma_re);
  output["sigma_im"] = format_vector<double>(sigma_im);

  output["nw"] = format_value<int>(nw);
  output["wmin"] = format_value<double>(wmin);
  output["wmax"] = format_value<double>(wmax);

  output["one_boson"] = format_vector<complex>(one);
  output["two_boson_normal"] = format_vector<double>(Gamma);
  output["two_boson_anomalous"] = format_vector<complex>(Delta);

  output["file_order"] = format_value<string>(file_order);
  output["file_mf"] = format_value<string>(file_mf);
  output["file_dos_en2"] = format_value<string>(file_dos_en2);
  output["file_sf_trs_trs"] = format_value<string>(file_sf_trs_trs);
  output["file_sf_lng_lng"] = format_value<string>(file_sf_lng_lng);
  output["file_sf_trs_lng"] = format_value<string>(file_sf_trs_lng);

  output["file_list"] = format_vector<string>({file_manifest,
                                               file_dos_en2, file_sf_trs_trs, file_sf_lng_lng, file_sf_trs_lng});

  output["common_file_list"] = format_vector<string>({file_order, file_mf, file_Js});

  auto end = std::chrono::system_clock::now();
  std::time_t end_time = std::chrono::system_clock::to_time_t(end);
  std::chrono::duration<double> elapsed_seconds = end - start;

  output["start_time"] = format_value<string>(chop_end(std::ctime(&start_time)));
  output["end_time"] = format_value<string>(chop_end(std::ctime(&end_time)));
  output["run_time"] = format_value<int>(elapsed_seconds.count());

  std::ofstream output_manifest(file_manifest);
  output_manifest << json_output(output) << endl;
  output_manifest.close();
  cout << "# --- [" << file_manifest << "]" << endl;
  cout << "# ... done #" << endl;

  cout << "# Writing two-magnon density of states file ..." << endl;
  write_dos(dos_en2, file_dos_en2);
  cout << "# --- [" << file_dos_en2 << "]" << endl;
  cout << "# ... done #" << endl;

  cout << "# Writing dynamical structure factor files ..." << endl;
  write_sf(sf_trs_trs, file_sf_trs_trs);
  cout << "# --- [" << file_sf_trs_trs << "]" << endl;
  write_sf(empty_channel, file_sf_lng_lng);
  cout << "# --- [" << file_sf_lng_lng << "]" << endl;
  write_sf(empty_channel, file_sf_trs_lng);
  cout << "# --- [" << file_sf_trs_lng << "]" << endl;
  cout << "# ... done #" << endl;

  cout << "# Ending run at " << std::ctime(&end_time);
  cout << "# Total run time = " << elapsed_seconds.count() << " [s]" << endl;
  cout << "################################################################################" << endl;

}
