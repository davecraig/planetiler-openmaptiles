/*
Copyright (c) 2024, MapTiler.com & OpenMapTiles contributors.
All rights reserved.

Code license: BSD 3-Clause License

Redistribution and use in source and binary forms, with or without
modification, are permitted provided that the following conditions are met:

* Redistributions of source code must retain the above copyright notice, this
  list of conditions and the following disclaimer.

* Redistributions in binary form must reproduce the above copyright notice,
  this list of conditions and the following disclaimer in the documentation
  and/or other materials provided with the distribution.

* Neither the name of the copyright holder nor the names of its
  contributors may be used to endorse or promote products derived from
  this software without specific prior written permission.

THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS "AS IS"
AND ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT LIMITED TO, THE
IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR PURPOSE ARE
DISCLAIMED. IN NO EVENT SHALL THE COPYRIGHT HOLDER OR CONTRIBUTORS BE LIABLE
FOR ANY DIRECT, INDIRECT, INCIDENTAL, SPECIAL, EXEMPLARY, OR CONSEQUENTIAL
DAMAGES (INCLUDING, BUT NOT LIMITED TO, PROCUREMENT OF SUBSTITUTE GOODS OR
SERVICES; LOSS OF USE, DATA, OR PROFITS; OR BUSINESS INTERRUPTION) HOWEVER
CAUSED AND ON ANY THEORY OF LIABILITY, WHETHER IN CONTRACT, STRICT LIABILITY,
OR TORT (INCLUDING NEGLIGENCE OR OTHERWISE) ARISING IN ANY WAY OUT OF THE USE
OF THIS SOFTWARE, EVEN IF ADVISED OF THE POSSIBILITY OF SUCH DAMAGE.

Design license: CC-BY 4.0

See https://github.com/openmaptiles/openmaptiles/blob/master/LICENSE.md for details on usage
*/
package org.openmaptiles.layers;

import static com.onthegomap.planetiler.util.MemoryEstimator.CLASS_HEADER_BYTES;
import static com.onthegomap.planetiler.util.MemoryEstimator.POINTER_BYTES;
import static com.onthegomap.planetiler.util.MemoryEstimator.estimateSize;
import static java.util.Map.entry;
import static org.openmaptiles.util.Utils.*;

import com.onthegomap.planetiler.FeatureCollector;
import com.onthegomap.planetiler.FeatureMerge;
import com.onthegomap.planetiler.ForwardingProfile;
import com.onthegomap.planetiler.VectorTile;
import com.onthegomap.planetiler.config.PlanetilerConfig;
import com.onthegomap.planetiler.expression.MultiExpression;
import com.onthegomap.planetiler.geo.GeoUtils;
import com.onthegomap.planetiler.geo.GeometryException;
import com.onthegomap.planetiler.reader.SourceFeature;
import com.onthegomap.planetiler.reader.osm.OsmElement;
import com.onthegomap.planetiler.reader.osm.OsmReader;
import com.onthegomap.planetiler.reader.osm.OsmRelationInfo;
import com.onthegomap.planetiler.stats.Stats;
import com.onthegomap.planetiler.util.MemoryEstimator;
import com.onthegomap.planetiler.util.Parse;
import com.onthegomap.planetiler.util.Translations;
import com.onthegomap.planetiler.util.ZoomFunction;
import java.util.ArrayList;
import java.util.Collections;
import java.util.Comparator;
import java.util.HashSet;
import java.util.List;
import java.util.Map;
import java.util.Objects;
import java.util.Set;
import java.util.concurrent.ConcurrentHashMap;
import java.util.concurrent.CopyOnWriteArrayList;
import java.util.concurrent.atomic.AtomicBoolean;
import java.util.regex.Matcher;
import java.util.regex.Pattern;
import org.locationtech.jts.geom.Geometry;
import org.locationtech.jts.geom.LineString;
import org.locationtech.jts.geom.prep.PreparedGeometry;
import org.locationtech.jts.geom.prep.PreparedGeometryFactory;
import org.openmaptiles.OpenMapTilesProfile;
import org.openmaptiles.generated.OpenMapTilesSchema;
import org.openmaptiles.generated.Tables;
import org.openmaptiles.util.OmtLanguageUtils;
import org.slf4j.Logger;
import org.slf4j.LoggerFactory;

/**
 * Defines the logic for generating map elements for roads, shipways, railroads, and paths in the {@code transportation}
 * layer from source features.
 * <p>
 * This class is ported to Java from
 * <a href="https://github.com/openmaptiles/openmaptiles/tree/master/layers/transportation">OpenMapTiles transportation
 * sql files</a>.
 */
public class Transportation implements
  OpenMapTilesSchema.Transportation,
  Tables.OsmAerialwayLinestring.Handler,
  Tables.OsmHighwayLinestring.Handler,
  Tables.OsmRailwayLinestring.Handler,
  Tables.OsmShipwayLinestring.Handler,
  Tables.OsmHighwayPolygon.Handler,
  Tables.OsmHighwayPoint.Handler,
  OpenMapTilesProfile.NaturalEarthProcessor,
  OpenMapTilesProfile.OsmAllProcessor,
  ForwardingProfile.LayerPostProcessor,
  ForwardingProfile.OsmRelationPreprocessor,
  OpenMapTilesProfile.IgnoreWikidata {

  /*
   * Generates the shape for roads, trails, ferries, railways with detailed
   * attributes for rendering, but not any names.  The transportation_name
   * layer includes names, but less detailed attributes.
   */

  private static final Logger LOGGER = LoggerFactory.getLogger(Transportation.class);
  /** The route=* values of the walking and cycling routes kept for Soundscape - see preprocessActiveRoute. */
  private static final Set<String> ACTIVE_ROUTE_TYPES = Set.of("hiking", "foot", "walking", "bicycle", "mtb");
  private static final Set<String> WALKING_ROUTE_TYPES = Set.of("hiking", "foot", "walking");
  /**
   * International, national, regional and then local networks, walking before cycling within each, then by id so the
   * order is stable. Only the order the routes are written in: which one names a way is up to the app.
   */
  private static final Comparator<ActiveRoute> ACTIVE_ROUTE_ORDERING = Comparator
    .<ActiveRoute>comparingInt(r -> activeRouteNetworkRank(r.network()))
    .thenComparingInt(r -> WALKING_ROUTE_TYPES.contains(r.type()) ? 0 : 1)
    .thenComparingLong(ActiveRoute::id);
  private static final Pattern GREAT_BRITAIN_REF_NETWORK_PATTERN = Pattern.compile("^[ABM][0-9ABM()]+");
  private static final Pattern IRELAND_REF_NETWORK_PATTERN = Pattern.compile("^[MNRL][0-9]+");
  private static final MultiExpression.Index<String> classMapping = FieldMappings.Class.index();
  private static final Set<String> RAILWAY_RAIL_VALUES = Set.of(
    FieldValues.SUBCLASS_RAIL,
    FieldValues.SUBCLASS_NARROW_GAUGE,
    FieldValues.SUBCLASS_PRESERVED,
    FieldValues.SUBCLASS_FUNICULAR
  );
  /**
   * The node tags that mark where a service actually stops, as opposed to the station or platform beside the track.
   * Both sit on the line itself, which is what makes them worth carrying: a stop node belongs to the line it is on, so
   * a consumer never has to guess which line serves a station from how close the two happen to be.
   */
  private static final Set<String> STOP_NODE_VALUES = Set.of("stop", "tram_stop");
  /**
   * The {@code public_transport=stop_position} mode tags that mean the same thing as each {@link #STOP_NODE_VALUES}
   * entry, heaviest mode first - see {@link #stopSubclass}. A list rather than a map because a node can carry more than
   * one mode and the first match wins, which needs an order.
   */
  private static final List<Map.Entry<String, String>> STOP_POSITION_MODES = List.of(
    Map.entry("train", "stop"),
    Map.entry("tram", "tram_stop")
  );
  private static final Set<String> RAILWAY_TRANSIT_VALUES = Set.of(
    FieldValues.SUBCLASS_SUBWAY,
    FieldValues.SUBCLASS_LIGHT_RAIL,
    FieldValues.SUBCLASS_MONORAIL,
    FieldValues.SUBCLASS_TRAM
  );
  private static final Set<String> SERVICE_VALUES = Set.of(
    FieldValues.SERVICE_SPUR,
    FieldValues.SERVICE_YARD,
    FieldValues.SERVICE_SIDING,
    FieldValues.SERVICE_CROSSOVER,
    FieldValues.SERVICE_DRIVEWAY,
    FieldValues.SERVICE_ALLEY,
    FieldValues.SERVICE_PARKING_AISLE
  );
  private static final Set<String> SURFACE_UNPAVED_VALUES = Set.of(
    "unpaved", "compacted", "dirt", "earth", "fine_gravel", "grass", "grass_paver", "gravel", "gravel_turf", "ground",
    "ice", "mud", "pebblestone", "salt", "sand", "snow", "woodchips"
  );
  private static final Set<String> SURFACE_PAVED_VALUES = Set.of(
    "paved", "asphalt", "cobblestone", "concrete", "concrete:lanes", "concrete:plates", "metal",
    "paving_stones", "sett", "unhewn_cobblestone", "wood", "grade1"
  );
  private static final Set<String> ACCESS_NO_VALUES = Set.of(
    "private", "no"
  );
  // ... and also Z4_MOTORWAY_NY_NETWORK, except those in Z5_MOTORWAYS_BY_NETWORK:
  private static final Set<RouteNetwork> Z5_TRUNK_BY_NETWORK = Set.of(
    RouteNetwork.CA_TRANSCANADA,
    RouteNetwork.CA_PROVINCIAL_ARTERIAL,
    RouteNetwork.US_INTERSTATE,
    RouteNetwork.US_HIGHWAY,
    RouteNetwork.GB_MOTORWAY,
    RouteNetwork.GB_TRUNK,
    RouteNetwork.IE_MOTORWAY,
    RouteNetwork.IE_NATIONAL,
    RouteNetwork.E_ROAD,
    RouteNetwork.A_ROAD
  );
  private static final Set<RouteNetwork> Z5_MOTORWAYS_BY_NETWORK = Set.of(
    RouteNetwork.GB_TRUNK,
    RouteNetwork.US_HIGHWAY
  );
  private static final Set<String> CA_AB_PRIMARY_AS_ARTERIAL_BY_REF = Set.of(
    "2", "3", "4"
  );
  private static final Set<String> CA_BC_AS_ARTERIAL_BY_REF = Set.of(
    "3", "5", "99"
  );
  private static final ZoomFunction.MeterToPixelThresholds MIN_LENGTH = ZoomFunction.meterThresholds()
    .put(7, 50)
    .put(6, 100)
    .put(5, 500)
    .put(4, 1_000);
  // ORDER BY network_type, network, LENGTH(ref), ref)
  private static final Comparator<RouteRelation> RELATION_ORDERING = Comparator
    .<RouteRelation>comparingInt(
      r -> r.networkType() != null ? r.networkType.ordinal() : Integer.MAX_VALUE)
    .thenComparing(routeRelation -> coalesce(routeRelation.network(), ""))
    .thenComparingInt(r -> r.ref().length())
    .thenComparing(RouteRelation::ref);
  private static final Set<Integer> ONEWAY_VALUES = Set.of(-1, 1);
  private final Map<String, Integer> MINZOOMS;
  private static final String LIMIT_MERGE_TAG = "__limit_merge";
  private static final String OSM_ID_MERGE_TAG = "__osm_id_merge";
  private static final String SIDEWALK_LEFT = "sidewalk_left";
  private static final String SIDEWALK_RIGHT = "sidewalk_right";
  private final AtomicBoolean loggedNoGb = new AtomicBoolean(false);
  // Soundscape: filled during the first pass by preprocessActiveRoute, read once it's over - see activeRouteRoot
  private final Map<Long, List<Long>> activeRouteParents = new ConcurrentHashMap<>();
  private final Map<Long, String> activeRouteNames = new ConcurrentHashMap<>();
  private final Map<Long, String> activeRouteNetworks = new ConcurrentHashMap<>();
  private final AtomicBoolean loggedNoIreland = new AtomicBoolean(false);
  private final boolean z13Paths;
  private final Stats stats;
  private final PlanetilerConfig config;
  private final Translations translations;
  private PreparedGeometry greatBritain = null;
  private PreparedGeometry ireland = null;

  public Transportation(Translations translations, PlanetilerConfig config, Stats stats) {
    this.config = config;
    this.translations = translations;
    this.stats = stats;
    z13Paths = config.arguments().getBoolean(
      "transportation_z13_paths",
      "transportation(_name) layer: show all paths on z13",
      false
    );
    MINZOOMS = Map.ofEntries(
      entry(FieldValues.CLASS_PATH, z13Paths ? 13 : 14),
      entry(FieldValues.CLASS_TRACK, 14),
      entry(FieldValues.CLASS_SERVICE, 13),
      entry(FieldValues.CLASS_MINOR, 13),
      entry(FieldValues.CLASS_RACEWAY, 12),
      entry(FieldValues.CLASS_TERTIARY, 11),
      entry(FieldValues.CLASS_BUSWAY, 11),
      entry(FieldValues.CLASS_BUS_GUIDEWAY, 11),
      entry(FieldValues.CLASS_SECONDARY, 9),
      entry(FieldValues.CLASS_PRIMARY, 7),
      entry(FieldValues.CLASS_TRUNK, 6),
      entry(FieldValues.CLASS_MOTORWAY, 4)
    );
  }

  /** Returns a value for {@code surface} tag constrained to a small set of known values from raw OSM data. */
  private static String surface(String value) {
    return value == null ? null : SURFACE_PAVED_VALUES.contains(value) ? FieldValues.SURFACE_PAVED :
      SURFACE_UNPAVED_VALUES.contains(value) ? FieldValues.SURFACE_UNPAVED : null;
  }

  /** Returns a value for {@code access} tag constrained to a small set of known values from raw OSM data. */
  private static String access(String value) {
    return value == null ? null : ACCESS_NO_VALUES.contains(value) ? "no" : null;
  }

  /** Returns a value for {@code service} tag constrained to a small set of known values from raw OSM data. */
  private static String service(String value) {
    return (value == null || !SERVICE_VALUES.contains(value)) ? null : value;
  }

  private static String railwayClass(String value) {
    return value == null ? null :
      RAILWAY_RAIL_VALUES.contains(value) ? "rail" :
      RAILWAY_TRANSIT_VALUES.contains(value) ? "transit" : null;
  }

  static String highwayClass(String highway, String publicTransport, String construction, String manMade) {
    return (!nullOrEmpty(highway) || !nullOrEmpty(publicTransport)) ? classMapping.getOrElse(Map.of(
      "highway", coalesce(highway, ""),
      "public_transport", coalesce(publicTransport, ""),
      "construction", coalesce(construction, "")
    ), null) : isBridgeOrPier(manMade) ? manMade : null;
  }

  static String highwaySubclass(String highwayClass, String publicTransport, String highway) {
    return FieldValues.CLASS_PATH.equals(highwayClass) ? coalesce(nullIfEmpty(publicTransport), highway) : null;
  }

  static boolean isFootwayOrSteps(String highway) {
    return "footway".equals(highway) || "steps".equals(highway);
  }

  static boolean isLink(String highway) {
    return highway != null && highway.endsWith("_link");
  }

  private static boolean isResidentialOrUnclassified(String highway) {
    return "residential".equals(highway) || "unclassified".equals(highway);
  }

  private static boolean isTrunkForZ5(String highway, List<RouteRelation> routeRelations) {
    // Allow trunk roads that are part of a nation's most important route network to show at z5
    if (!"trunk".equals(highway)) {
      return false;
    }
    return routeRelations.stream()
      .map(RouteRelation::networkType)
      .filter(Objects::nonNull)
      .anyMatch(Z5_TRUNK_BY_NETWORK::contains);
  }

  private static boolean isMotorwayWithNetworkForZ4(List<RouteRelation> routeRelations) {
    // All roads in network included in osm_national_network except gb-trunk and us-highway
    return routeRelations.stream()
      .map(RouteRelation::networkType)
      .filter(Objects::nonNull)
      .filter(nt -> !Z5_MOTORWAYS_BY_NETWORK.contains(nt))
      .anyMatch(Z5_TRUNK_BY_NETWORK::contains);
  }

  private static boolean isMotorwayWoNetworkForZ4(List<RouteRelation> routeRelations) {
    // All motorways without network (e.g. EU, Asia, South America)
    return routeRelations.stream()
      .map(RouteRelation::networkType)
      .noneMatch(Objects::nonNull);
  }

  private static boolean isMotorwayForZ4(List<RouteRelation> routeRelations) {
    if (isMotorwayWoNetworkForZ4(routeRelations)) {
      return true;
    }
    return isMotorwayWithNetworkForZ4(routeRelations);
  }

  private static boolean isDrivewayOrParkingAisle(String service) {
    return FieldValues.SERVICE_PARKING_AISLE.equals(service) || FieldValues.SERVICE_DRIVEWAY.equals(service);
  }

  private static boolean isBridgeOrPier(String manMade) {
    return "bridge".equals(manMade) || "pier".equals(manMade);
  }

  @Override
  public void processNaturalEarth(String table, SourceFeature feature,
    FeatureCollector features) {
    if (!"ne_10m_admin_0_countries".equals(table)) {
      return;
    }
    // multiple threads call this method concurrently, GB (or IE) polygon *should* only be found
    // once, but just to be safe synchronize updates to that field
    if (feature.hasTag("iso_a2", "GB")) {
      try {
        var prepared = PreparedGeometryFactory.prepare(
          feature.polygon().buffer(GeoUtils.metersToPixelAtEquator(0, 10_000) / 256d)
        );
        synchronized (this) {
          greatBritain = prepared;
        }
      } catch (GeometryException e) {
        LOGGER.error("Failed to get Great Britain Polygon: " + e);
      }
    } else if (feature.hasTag("iso_a2", "IE")) {
      try {
        var prepared = PreparedGeometryFactory.prepare(
          feature.polygon().buffer(GeoUtils.metersToPixelAtEquator(0, 10_000) / 256d)
        );
        synchronized (this) {
          ireland = prepared;
        }
      } catch (GeometryException e) {
        LOGGER.error("Failed to get Ireland Polygon: " + e);
      }
    }
  }

  @Override
  public List<OsmRelationInfo> preprocessOsmRelation(OsmElement.Relation relation) {
    // One record per relation: OsmReader keeps a single info per relation id, so a second one returned here for the
    // same relation silently replaces the first. A hiking route that OpenMapTiles ranks as a RouteRelation travels
    // inside the ActiveRoute instead - see getRouteRelations.
    RouteRelation routeRelation = preprocessRouteRelation(relation);
    ActiveRoute activeRoute = preprocessActiveRoute(relation, routeRelation);
    if (activeRoute != null) {
      return List.of(activeRoute);
    }
    return routeRelation == null ? null : List.of(routeRelation);
  }

  /**
   * Soundscape: every walking and cycling route a way belongs to, kept whole rather than ranked down to one. A blind
   * walker hears an unnamed path as "Path" unless something names it, and since mappers moved route names off the ways
   * and onto the route relations - which is right for OSM - the relation is the only place left to find "West Highland
   * Way". A way commonly carries several routes at once (five local trails share one track near Aberfoyle, OSM way
   * 1571391224), and the app will later let the user pick one of them to follow, so none is dropped here: which one
   * names the way is the app's choice.
   * <p>
   * Long routes are built from sections - "West Highland Way (Milngavie to Drymen part 1)" is in "West Highland Way
   * (Milngavie to Drymen)", which is in the superroute "West Highland Way" - so the parents of every member relation
   * are recorded here too, for {@link #activeRouteRoot} to walk up once the first pass is over.
   * <p>
   * Kept apart from {@link RouteRelation}, which the OpenMapTiles minzoom, network and transportation_name route_N
   * logic is built on: adding foot and cycle routes to that would change what OpenMapTiles itself does with them.
   */
  private ActiveRoute preprocessActiveRoute(OsmElement.Relation relation, RouteRelation routeRelation) {
    String route = relation.getString("route");
    if (route == null || !ACTIVE_ROUTE_TYPES.contains(route) ||
      !relation.hasTag("type", "route", "superroute")) {
      return null;
    }
    String name = nullIfEmpty(relation.getString("name"));
    String network = nullIfEmpty(relation.getString("network"));
    if (name != null) {
      activeRouteNames.put(relation.id(), name);
    }
    if (network != null) {
      activeRouteNetworks.put(relation.id(), network);
    }
    for (var member : relation.members()) {
      if (member.type() == OsmElement.Type.RELATION) {
        activeRouteParents.computeIfAbsent(member.ref(), k -> new CopyOnWriteArrayList<>()).add(relation.id());
      }
    }
    String ref = nullIfEmpty(relation.getString("ref"));
    if (name == null && ref == null) {
      // Nothing to call it, and nothing a user could choose it by
      return null;
    }
    return new ActiveRoute(
      relation.id(),
      route,
      network,
      nullIfEmpty(relation.getString("network:type")),
      ref,
      name,
      coalesce(nullIfEmpty(relation.getString("colour")), nullIfEmpty(relation.getString("ref:colour"))),
      nullIfEmpty(relation.getString("osmc:symbol")),
      routeRelation
    );
  }

  /**
   * The id of the whole route {@code id} is a section of, or {@code id} itself if it is not a section - see
   * {@link #preprocessActiveRoute}. Only valid once the first pass over the relations is complete.
   * <p>
   * Walks up only through parents on the same network. The superroute "West Highland Way" is itself part of the
   * international "Eastern Continental Trail", as is the regional Clyde Coastal Path, and a walker on either is on the
   * West Highland Way or the Clyde Coastal Path rather than on a trail from Florida. Where a section has several
   * parents on its network, the lowest id is taken so that every build picks the same one.
   */
  long activeRouteRoot(long id) {
    String network = activeRouteNetworks.get(id);
    if (network == null) {
      return id;
    }
    long current = id;
    // Bounded, so that relations listing each other can't hang the build
    for (int depth = 0; depth < 10; depth++) {
      List<Long> parents = activeRouteParents.get(current);
      if (parents == null) {
        break;
      }
      long next = Long.MAX_VALUE;
      for (long parent : parents) {
        if (parent != id && network.equals(activeRouteNetworks.get(parent))) {
          next = Math.min(next, parent);
        }
      }
      if (next == Long.MAX_VALUE) {
        break;
      }
      current = next;
    }
    return current;
  }

  /**
   * The walking and cycling routes {@code element} belongs to, best known first, each once with the role it has in it -
   * see {@link #preprocessActiveRoute}.
   */
  List<OsmReader.RelationMember<ActiveRoute>> getActiveRoutes(SourceFeature element) {
    List<OsmReader.RelationMember<ActiveRoute>> result = new ArrayList<>();
    Set<Long> seen = new HashSet<>();
    for (var member : element.relationInfo(ActiveRoute.class)) {
      if (seen.add(member.relation().id())) {
        result.add(member);
      }
    }
    result.sort(Comparator.comparing(OsmReader.RelationMember::relation, ACTIVE_ROUTE_ORDERING));
    return result;
  }

  private RouteRelation preprocessRouteRelation(OsmElement.Relation relation) {
    if (relation.hasTag("route", "road", "hiking")) {
      RouteNetwork networkType = null;
      String network = relation.getString("network");
      String ref = relation.getString("ref");
      String name = nullIfEmpty(relation.getString("name"));
      String colour = coalesce(
        nullIfEmpty(relation.getString("colour")), nullIfEmpty(relation.getString("ref:colour")));

      if ("US:I".equals(network)) {
        networkType = RouteNetwork.US_INTERSTATE;
      } else if ("US:US".equals(network)) {
        networkType = RouteNetwork.US_HIGHWAY;
      } else if (network != null && network.length() == 5 && network.startsWith("US:")) {
        networkType = RouteNetwork.US_STATE;
      } else if (network != null && network.startsWith("CA:transcanada")) {
        networkType = RouteNetwork.CA_TRANSCANADA;
      } else if ("CA:QC:A".equals(network)) {
        networkType = RouteNetwork.CA_PROVINCIAL_ARTERIAL;
      } else if ("CA:ON:primary".equals(network)) {
        if (ref != null && ref.length() == 3 && ref.startsWith("4")) {
          networkType = RouteNetwork.CA_PROVINCIAL_ARTERIAL;
        } else if ("QEW".equals(ref)) {
          networkType = RouteNetwork.CA_PROVINCIAL_ARTERIAL;
        } else {
          networkType = RouteNetwork.CA_PROVINCIAL;
        }
      } else if ("CA:MB:PTH".equals(network) && "75".equals(ref)) {
        networkType = RouteNetwork.CA_PROVINCIAL_ARTERIAL;
      } else if ("CA:AB:primary".equals(network) && ref != null && CA_AB_PRIMARY_AS_ARTERIAL_BY_REF.contains(ref)) {
        networkType = RouteNetwork.CA_PROVINCIAL_ARTERIAL;
      } else if ("CA:BC".equals(network) && ref != null && CA_BC_AS_ARTERIAL_BY_REF.contains(ref)) {
        networkType = RouteNetwork.CA_PROVINCIAL_ARTERIAL;
      } else if (network != null && ((network.length() == 5 && network.startsWith("CA:")) ||
        (network.length() >= 6 && network.startsWith("CA:") && network.charAt(5) == ':'))) {
        // in SQL: LIKE 'CA:__' OR network LIKE 'CA:__:%'; but wanted to avoid regexp hence more ugly
        networkType = RouteNetwork.CA_PROVINCIAL;
      }

      int rank = switch (coalesce(network, "")) {
        case "iwn", "nwn", "rwn" -> 1;
        case "lwn" -> 2;
        default -> (relation.hasTag("osmc:symbol") || relation.hasTag("colour")) ? 2 : 3;
      };

      if (network != null || rank < 3) {
        return new RouteRelation(coalesce(ref, ""), network, name, colour, networkType, (byte) rank, relation.id());
      }
    }
    return null;
  }

  private static int activeRouteNetworkRank(String network) {
    return switch (coalesce(network, "")) {
      case "iwn", "icn" -> 0;
      case "nwn", "ncn" -> 1;
      case "rwn", "rcn" -> 2;
      case "lwn", "lcn" -> 3;
      default -> 4;
    };
  }

  List<RouteRelation> getRouteRelations(Tables.OsmHighwayLinestring element) {
    String ref = element.ref();
    List<RouteRelation> relations = new ArrayList<>();
    for (var member : element.source().relationInfo(RouteRelation.class)) {
      relations.add(member.relation());
    }
    // Soundscape: and the hiking routes that arrive inside an ActiveRoute - see preprocessOsmRelation
    for (var member : element.source().relationInfo(ActiveRoute.class)) {
      if (member.relation().omtRoute() != null) {
        relations.add(member.relation().omtRoute());
      }
    }
    List<RouteRelation> result = new ArrayList<>(relations.size() + 1);
    for (var relation : relations) {
      // avoid duplicates - list should be very small and usually only one
      if (!result.contains(relation)) {
        result.add(relation);
      }
    }
    if (ref != null) {
      // GB doesn't use regular relations like everywhere else, so if we are
      // in GB then use a naming convention instead.
      Matcher refMatcher = GREAT_BRITAIN_REF_NETWORK_PATTERN.matcher(ref);
      if (refMatcher.find()) {
        if (greatBritain == null) {
          if (!loggedNoGb.get() && loggedNoGb.compareAndSet(false, true)) {
            LOGGER.warn("No GB polygon for inferring route network types");
          }
        } else {
          try {
            Geometry wayGeometry = element.source().worldGeometry();
            if (greatBritain.intersects(wayGeometry)) {
              Transportation.RouteNetwork networkType = switch (element.highway()) {
                case "motorway" -> Transportation.RouteNetwork.GB_MOTORWAY;
                case "trunk" -> RouteNetwork.GB_TRUNK;
                case "primary", "secondary" -> RouteNetwork.GB_PRIMARY;
                default -> null;
              };
              result.add(new RouteRelation(refMatcher.group(),
                networkType == null ? null : networkType.network,
                null, null,
                networkType, (byte) -1, 0));
            }
          } catch (GeometryException e) {
            e.log(stats, "omt_transportation_name_gb_test",
              "Unable to test highway against GB route network: " + element.source().id());
          }
        }
      }
      // Similarly Ireland.
      refMatcher = IRELAND_REF_NETWORK_PATTERN.matcher(ref);
      if (refMatcher.find()) {
        if (ireland == null) {
          if (!loggedNoIreland.get() && loggedNoIreland.compareAndSet(false, true)) {
            LOGGER.warn("No IE polygon for inferring route network types");
          }
        } else {
          try {
            Geometry wayGeometry = element.source().worldGeometry();
            if (ireland.intersects(wayGeometry)) {
              String highway = coalesce(element.highway(), "");
              Transportation.RouteNetwork networkType = switch (highway) {
                case "motorway" -> Transportation.RouteNetwork.IE_MOTORWAY;
                case "trunk", "primary" -> RouteNetwork.IE_NATIONAL;
                default -> RouteNetwork.IE_REGIONAL;
              };
              result.add(new RouteRelation(refMatcher.group(),
                networkType.network, null, null,
                networkType, (byte) -1, 0));
            }
          } catch (GeometryException e) {
            e.log(stats, "omt_transportation_name_ie_test",
              "Unable to test highway against IE route network: " + element.source().id());
          }
        }
      }
    }
    Collections.sort(result);
    return result;
  }

  RouteRelation getRouteRelation(Tables.OsmHighwayLinestring element) {
    List<RouteRelation> all = getRouteRelations(element);
    return all.isEmpty() ? null : all.getFirst();
  }

  @Override
  public void process(Tables.OsmHighwayLinestring element, FeatureCollector features) {
    if (element.isArea()) {
      return;
    }

    RouteRelation routeRelation = getRouteRelation(element);
    RouteNetwork networkType = routeRelation != null ? routeRelation.networkType : null;

    String name = nullIfEmpty(element.name());
    String ref = nullIfEmpty(element.ref());

    String highway = element.highway();
    String highwayClass = highwayClass(element.highway(), element.publicTransport(), element.construction(),
      element.manMade());
    String service = service(element.service());
    if (highwayClass != null) {
      if (isPierPolygon(element)) {
        return;
      }
      int minzoom = getMinzoom(element, highwayClass);

      if (minzoom > config.maxzoom()) {
        return;
      }

      boolean highwayRamp = isLink(highway);
      Integer rampAboveZ12 = (highwayRamp || element.isRamp()) ? 1 : null;
      Integer rampBelowZ12 = highwayRamp ? 1 : null;

      boolean expressway = element.expressway() && !"motorway".equals(highway) && !(element.isRamp() || highwayRamp);

      FeatureCollector.Feature feature = features.line(LAYER_NAME).setBufferPixels(BUFFER_SIZE)
        // main attributes at all zoom levels (used for grouping <= z8)
        .setAttr(Fields.CLASS, highwayClass)
        .setAttr(Fields.SUBCLASS, highwaySubclass(highwayClass, element.publicTransport(), highway))
        .setAttr(Fields.NETWORK, networkType != null ? networkType.name : null)
        .setAttrWithMinSize(Fields.BRUNNEL, brunnel(element.isBridge(), element.isTunnel(), element.isFord()), 4, 4, 12)
        // z8+
        .setAttrWithMinzoom(Fields.EXPRESSWAY, expressway ? 1 : null, 8)
        // z9+
        .setAttrWithMinSize(Fields.LAYER, nullIfLong(element.layer(), 0), 4, 9, 12)
        .setAttrWithMinzoom(Fields.BICYCLE, nullIfEmpty(element.bicycle()), 9)
        .setAttrWithMinzoom(Fields.FOOT, nullIfEmpty(element.foot()), 9)
        .setAttrWithMinzoom(Fields.HORSE, nullIfEmpty(element.horse()), 9)
        .setAttrWithMinzoom(Fields.MTB_SCALE, nullIfEmpty(element.mtbScale()), 9)
        .setAttrWithMinzoom(Fields.ACCESS, access(element.access()), 9)
        .setAttrWithMinzoom(Fields.TOLL, element.toll() ? 1 : null, 9)
        // sometimes z9+, sometimes z12+
        .setAttr(Fields.RAMP, minzoom >= 12 ? rampAboveZ12 :
          ((ZoomFunction<Integer>) z -> z < 9 ? null : z >= 12 ? rampAboveZ12 : rampBelowZ12))
        // z12+
        .setAttrWithMinzoom(Fields.SERVICE, service, 12)
        .setAttrWithMinzoom(Fields.ONEWAY, nullIfInt(element.isOneway(), 0), 12)
        .setAttrWithMinzoom(Fields.SURFACE, surface(coalesce(element.surface(), element.tracktype())), 12)
        // max zoom only
        .setAttrWithMinzoom("name", name, config.maxzoom())
        .setAttrWithMinzoom("ref", ref, config.maxzoom())
        .setAttrWithMinzoom("tunnel_name", element.source().getTag("tunnel:name"), config.maxzoom())
        .setAttrWithMinzoom("junction", nullIfEmpty(element.junction()), config.maxzoom())
        .setAttrWithMinzoom("footway", nullIfEmpty(element.footway()), config.maxzoom())
        .setMinPixelSize(0) // merge during post-processing, then limit by size
        .setSortKey(element.zOrder())
        .setMinZoom(minzoom);

      if (isFootwayOrSteps(highway)) {
        feature
          .setAttr(Fields.LEVEL, Parse.parseLongOrNull(element.source().getTag("level")))
          .setAttr(Fields.INDOOR, element.indoor() ? 1 : null);
      }

      if (FieldValues.CLASS_PATH.equals(highwayClass) || FieldValues.CLASS_TRACK.equals(highwayClass)) {
        setPathCharacterAttrs(feature, element.source());
      }
      if (SIDEWALK_ROAD_CLASSES.contains(highwayClass)) {
        setSidewalkAttrs(feature, element.source());
      }
      if (isCrossingWay(highway, element.footway(), element.source())) {
        setCrossingWayAttrs(feature, element.source());
      }
      setActiveRouteAttrs(feature, element.source());
    }
  }

  /**
   * Soundscape: what a path or track is like underfoot and how plain it is to follow, at max zoom only. OpenMapTiles'
   * {@code surface} is just paved or unpaved, which makes a compacted gravel path and the grass and dirt paths leaving
   * it all the same - yet that difference is what a walker follows, and what tells which arm of a junction carries on
   * the path they're on. So the OSM values are passed through: {@code surface_raw} (the {@code surface} key is taken),
   * {@code tracktype}, {@code trail_visibility}, {@code width} in metres and {@code informal}. Roads are left out,
   * being almost all asphalt.
   */
  private void setPathCharacterAttrs(FeatureCollector.Feature feature, SourceFeature source) {
    int maxzoom = config.maxzoom();
    setIfPresent(feature, "surface_raw", nullIfEmpty(source.getString("surface")), maxzoom);
    setIfPresent(feature, "tracktype", nullIfEmpty(source.getString("tracktype")), maxzoom);
    setIfPresent(feature, "trail_visibility", nullIfEmpty(source.getString("trail_visibility")), maxzoom);
    Double width = Parse.meters(source.getTag("width"));
    if (width != null && width > 0) {
      // "0.5 m" and "0.5" are the same width and so one tile value; to the centimetre, so 1.4999 is 1.5
      setIfPresent(feature, "width", Math.round(width * 100) / 100d, maxzoom);
    }
    setIfPresent(feature, "informal", source.hasTag("informal", "yes") ? 1 : null, maxzoom);
  }

  /** Soundscape: the road classes a pavement can run beside - see {@link #setSidewalkAttrs}. */
  private static final Set<String> SIDEWALK_ROAD_CLASSES = Set.of(
    FieldValues.CLASS_MOTORWAY, FieldValues.CLASS_TRUNK, FieldValues.CLASS_PRIMARY, FieldValues.CLASS_SECONDARY,
    FieldValues.CLASS_TERTIARY, FieldValues.CLASS_MINOR, FieldValues.CLASS_SERVICE, FieldValues.CLASS_BUSWAY
  );

  /**
   * Soundscape: whether a road has a pavement on each side, at max zoom only, as {@code sidewalk_left} and
   * {@code sidewalk_right}: {@code yes}, {@code no} or {@code separate} (mapped as a footway of its own). Left and
   * right are of the way's own direction, which is why a road with different sides isn't merged - see
   * {@link #postProcess}. An untagged road has neither, which is unknown, not none. Working out where a walk crossed a
   * road needs this: on a road with no pavements people walk in the road, so which side of it the GPS puts them says
   * nothing.
   * <p>
   * OSM tags this several ways. {@code sidewalk=both|left|right|no|none|separate} gives both sides at once, and
   * {@code sidewalk=yes} is taken as both. {@code sidewalk:both} overrides it, and {@code sidewalk:left} and
   * {@code sidewalk:right} override each side.
   */
  static String[] sidewalkSides(SourceFeature source) {
    String left = null;
    String right = null;
    String sidewalk = source.getString("sidewalk");
    if (sidewalk != null) {
      switch (sidewalk) {
        case "both", "yes" -> left = right = "yes";
        case "left" -> {
          left = "yes";
          right = "no";
        }
        case "right" -> {
          left = "no";
          right = "yes";
        }
        case "no", "none" -> left = right = "no";
        case "separate" -> left = right = "separate";
        default -> {
        }
      }
    }
    String both = sidewalkSide(source.getString("sidewalk:both"));
    if (both != null) {
      left = right = both;
    }
    left = coalesce(sidewalkSide(source.getString("sidewalk:left")), left);
    right = coalesce(sidewalkSide(source.getString("sidewalk:right")), right);
    return new String[]{left, right};
  }

  private static String sidewalkSide(String value) {
    if (value == null) {
      return null;
    }
    return switch (value) {
      case "yes" -> "yes";
      case "no", "none" -> "no";
      case "separate" -> "separate";
      default -> null;
    };
  }

  private void setSidewalkAttrs(FeatureCollector.Feature feature, SourceFeature source) {
    int maxzoom = config.maxzoom();
    String[] sides = sidewalkSides(source);
    setIfPresent(feature, SIDEWALK_LEFT, sides[0], maxzoom);
    setIfPresent(feature, SIDEWALK_RIGHT, sides[1], maxzoom);
  }

  /**
   * Soundscape: route_1_*, route_2_* ... for every walking and cycling route the way belongs to - see
   * {@link #preprocessActiveRoute}. Max zoom only, where the transportation layer only merges pieces of the same OSM
   * way, so every piece keeps them. Repeated values cost little: a tile stores each distinct value once per layer.
   */
  private void setActiveRouteAttrs(FeatureCollector.Feature feature, SourceFeature source) {
    int maxzoom = config.maxzoom();
    int index = 0;
    for (var member : getActiveRoutes(source)) {
      ActiveRoute route = member.relation();
      String prefix = "route_" + (++index) + "_";
      feature
        .setAttrWithMinzoom(prefix + "id", route.id(), maxzoom)
        .setAttrWithMinzoom(prefix + "type", route.type(), maxzoom);
      setIfPresent(feature, prefix + "network", route.network(), maxzoom);
      setIfPresent(feature, prefix + "network_type", route.networkType(), maxzoom);
      setIfPresent(feature, prefix + "ref", route.ref(), maxzoom);
      setIfPresent(feature, prefix + "name", route.name(), maxzoom);
      setIfPresent(feature, prefix + "colour", route.colour(), maxzoom);
      setIfPresent(feature, prefix + "osmc_symbol", route.osmcSymbol(), maxzoom);
      setIfPresent(feature, prefix + "role", nullIfEmpty(member.role()), maxzoom);
      long root = activeRouteRoot(route.id());
      if (root != route.id()) {
        feature.setAttrWithMinzoom(prefix + "root_id", root, maxzoom);
        setIfPresent(feature, prefix + "root_name", activeRouteNames.get(root), maxzoom);
      }
    }
  }

  /** A null value still costs a per-zoom attribute map, so leave the attribute off instead. */
  private static void setIfPresent(FeatureCollector.Feature feature, String key, Object value, int minzoom) {
    if (value != null) {
      feature.setAttrWithMinzoom(key, value, minzoom);
    }
  }

  /**
   * A crossing point, at max zoom only. Every {@code highway=crossing} node is one, including a bare one with no
   * {@code crossing=*}: lots of crossings are mapped like that, and knowing there is a crossing at all is most of what
   * a walker needs. Its {@code crossing} attribute is then absent, which means unknown. A node with a
   * {@code crossing=*} value and some other highway tag is kept as before. The {@code highway=traffic_signals} nodes
   * that are crossings come from {@link #processAllOsm}, as that tag is in no OpenMapTiles mapping.
   */
  @Override
  public void process(Tables.OsmHighwayPoint element, FeatureCollector features) {
    String crossing = nullIfEmpty(element.crossing());
    if (crossing != null || "crossing".equals(element.highway())) {
      addCrossing(element.source(), crossing, element.layer(), features);
    }
  }

  /**
   * Soundscape: a crossing mapped on the signals node itself - {@code highway=traffic_signals} with {@code crossing=*}
   * - rather than on a {@code highway=crossing} node. Common at signalled junctions, which are the crossings with a
   * button and a sound. {@code crossing=no} says there is no crossing at these signals, so isn't one.
   */
  static boolean isTrafficSignalsCrossing(SourceFeature feature) {
    String crossing = nullIfEmpty(feature.getString("crossing"));
    return feature.isPoint() && feature.hasTag("highway", "traffic_signals") && crossing != null &&
      !"no".equals(crossing);
  }

  /**
   * Soundscape: the OSM tags describing a crossing, passed through as they are, on crossing points and on crossing ways
   * alike. {@code crossing_ref} is the UK kind of crossing (zebra, pelican, puffin, toucan) and
   * {@code crossing:signals} the newer tag for whether it has lights. {@code traffic_signals:vibration} (a spinning
   * cone under the button) and {@code traffic_signals:arrow} (a tactile arrow on the box) say what a blind walker can
   * feel.
   */
  private static final List<String> CROSSING_DETAIL_TAGS = List.of(
    "button_operated", "crossing:island", "crossing:markings", "crossing:signals", "crossing_ref", "kerb",
    "kerb:height", "tactile_paving", "traffic_signals:sound", "traffic_signals:vibration", "traffic_signals:arrow"
  );

  /**
   * Soundscape: a railway crossed on foot - {@code railway=crossing}, a path over it, or
   * {@code railway=level_crossing}, a road over it, which someone walking along that road's pavement crosses too, and
   * the same two for trams, {@code tram_crossing} and {@code tram_level_crossing}. These are
   * {@code class=railway_crossing}, as versions of the app that don't know about them would call out a
   * {@code class=crossing} as a road crossing, once for each track. A node also tagged {@code highway=crossing} already
   * comes through {@link #process} as {@code class=crossing}, so isn't added twice; {@link #addCrossing} marks either
   * with its {@code railway} value, which tells the app which kind it is.
   */
  static boolean isRailwayCrossing(SourceFeature feature) {
    return feature.isPoint() && isRailwayCrossingValue(feature) && !feature.hasTag("highway", "crossing");
  }

  private static boolean isRailwayCrossingValue(SourceFeature source) {
    return source.hasTag("railway", "crossing", "level_crossing", "tram_crossing", "tram_level_crossing");
  }

  /**
   * Soundscape: what a rail crossing has to warn of a train - barriers, a bell, lights - whether it's on demand or
   * staffed, and the St Andrew's cross sign. Only looked for on a rail crossing.
   */
  private static final List<String> RAIL_CROSSING_DETAIL_TAGS = List.of(
    "crossing:barrier", "crossing:bell", "crossing:light", "crossing:activation", "crossing:on_demand",
    "crossing:saltire", "crossing:supervision"
  );

  /**
   * Soundscape: a kerb node, mapped on the footway either side of a crossing rather than on the crossing itself - so
   * the crossing point often says nothing of its kerbs, or tactile paving, and these do. A {@code barrier=kerb} node,
   * or an older one with only {@code kerb=*}. That tag also turns up on bus stops and platforms, for the height of the
   * kerb the bus pulls up to, so a {@code kerb=*} node that is anything else isn't taken. A crossing node keeps its
   * kerb as an attribute - see {@link #addCrossing} - so isn't one either. A kerb drawn as a line along a road isn't
   * taken.
   */
  static boolean isKerb(SourceFeature feature) {
    if (!feature.isPoint() || feature.hasTag("highway", "crossing")) {
      return false;
    }
    if (feature.hasTag("barrier", "kerb")) {
      return true;
    }
    return !nullOrEmpty(feature.getString("kerb")) && !feature.hasTag("highway") && !feature.hasTag("railway") &&
      !feature.hasTag("public_transport") && !feature.hasTag("barrier");
  }

  /** Soundscape: what a kerb node tells someone feeling for it - see {@link #isKerb}. */
  private static final List<String> KERB_DETAIL_TAGS = List.of("kerb", "kerb:height", "tactile_paving");

  private void addKerb(SourceFeature source, FeatureCollector features) {
    var feature = features.point(LAYER_NAME)
      .setBufferPixels(BUFFER_SIZE)
      .setAttr(Fields.CLASS, "kerb")
      .setMinZoom(config.maxzoom());
    for (String tag : KERB_DETAIL_TAGS) {
      feature.setAttr(tag, source.getTag(tag));
    }
  }

  private void addCrossing(SourceFeature source, String crossing, long layer, FeatureCollector features) {
    var feature = features.point(LAYER_NAME)
      .setBufferPixels(BUFFER_SIZE)
      .setAttr(Fields.CLASS, isRailwayCrossing(source) ? "railway_crossing" : "crossing")
      .setAttr(Fields.LAYER, nullIfLong(layer, 0))
      .setAttr("crossing", crossing)
      .setSortKeyDescending(source.getWayZorder())
      .setMinZoom(config.maxzoom());
    for (String tag : CROSSING_DETAIL_TAGS) {
      feature.setAttr(tag, source.getTag(tag));
    }
    if (isRailwayCrossingValue(source)) {
      feature.setAttr("railway", source.getString("railway"));
      for (String tag : RAIL_CROSSING_DETAIL_TAGS) {
        feature.setAttr(tag, source.getTag(tag));
      }
    }
  }

  /**
   * Soundscape: a crossing drawn as a way of its own ({@code footway=crossing}) - usually where a separately mapped
   * pavement crosses a side road - carries the same tags as a crossing point, at max zoom only. The node in its middle
   * is often tagged as well, but not always, and sometimes only the way is. A cycle track or path crossing a road is
   * tagged the same way under its own key - see {@link #isCrossingWay}.
   */
  /**
   * Soundscape: whether a way is a crossing: {@code footway=crossing}, or {@code cycleway=crossing} on a
   * {@code highway=cycleway} or {@code path=crossing} on a {@code highway=path} - shared paths a walker uses too. The
   * last two are only taken on their own highway type, as {@code cycleway=*} on a road describes its cycle lanes.
   */
  static boolean isCrossingWay(String highway, String footway, SourceFeature source) {
    return "crossing".equals(footway) ||
      ("cycleway".equals(highway) && source.hasTag("cycleway", "crossing")) ||
      ("path".equals(highway) && source.hasTag("path", "crossing"));
  }

  private void setCrossingWayAttrs(FeatureCollector.Feature feature, SourceFeature source) {
    int maxzoom = config.maxzoom();
    setIfPresent(feature, "crossing", nullIfEmpty(source.getString("crossing")), maxzoom);
    for (String tag : CROSSING_DETAIL_TAGS) {
      setIfPresent(feature, tag, nullIfEmpty(source.getString(tag)), maxzoom);
    }
  }

  int getMinzoom(Tables.OsmHighwayLinestring element, String highwayClass) {
    List<RouteRelation> routeRelations = getRouteRelations(element);
    int routeRank = 3;
    for (var rel : routeRelations) {
      if (rel.intRank() < routeRank) {
        routeRank = rel.intRank();
      }
    }
    String highway = element.highway();
    String construction = element.construction();

    int minzoom;
    if ("pier".equals(element.manMade())) {
      minzoom = 13;
    } else if (isResidentialOrUnclassified(highway)) {
      minzoom = 12;
    } else {
      String baseClass = highwayClass.replace("_construction", "");
      minzoom = switch (baseClass) {
        case FieldValues.CLASS_SERVICE -> isDrivewayOrParkingAisle(service(element.service())) ? 14 : 13;
        case FieldValues.CLASS_TRACK, FieldValues.CLASS_PATH -> routeRank == 1 ? 12 :
          (z13Paths || !nullOrEmpty(element.name()) || routeRank <= 2 || !nullOrEmpty(element.sacScale())) ? 13 : 14;
        case FieldValues.CLASS_TRUNK -> {
          boolean z5trunk = isTrunkForZ5(highway, routeRelations);
          // and if it is good for Z5, it may be good also for Z4 (see CLASS_MOTORWAY bellow):
          String clazz = FieldValues.CLASS_TRUNK;
          if (z5trunk && isMotorwayWithNetworkForZ4(routeRelations)) {
            clazz = FieldValues.CLASS_MOTORWAY;
            z5trunk = false;
          }
          yield (z5trunk) ? 5 : MINZOOMS.getOrDefault(clazz, Integer.MAX_VALUE);
        }
        case FieldValues.CLASS_MOTORWAY -> isMotorwayForZ4(routeRelations) ?
          MINZOOMS.getOrDefault(FieldValues.CLASS_MOTORWAY, Integer.MAX_VALUE) : 5;
        default -> MINZOOMS.getOrDefault(baseClass, Integer.MAX_VALUE);
      };
    }

    if (isLink(highway) || isLink(construction)) {
      minzoom = Math.max(minzoom, 9);
    }
    return minzoom;
  }

  private boolean isPierPolygon(Tables.OsmHighwayLinestring element) {
    if ("pier".equals(element.manMade())) {
      try {
        if (element.source().worldGeometry()instanceof LineString lineString && lineString.isClosed()) {
          // ignore this because it's a polygon
          return true;
        }
      } catch (GeometryException e) {
        e.log(stats, "omt_transportation_pier",
          "Unable to decode pier geometry for " + element.source().id());
        return true;
      }
    }
    return false;
  }

  /**
   * Emits the stop nodes, which OSM places directly on the line at the point a service actually stops - see
   * {@link #stopSubclass} for the taggings that count as one.
   *
   * These say where a service calls in a way that a {@code railway=station} point or platform polygon cannot: a station
   * is a place beside the tracks, and in a dense area several lines run past one without any of them stopping there. A
   * stop node is on the line itself and belongs to it, so a consumer can say which line stops where without guessing
   * from proximity.
   *
   * Emitted into {@code transportation} rather than {@code transportation_name} - where the motorway junction nodes
   * live - because the consumer already parses this layer, and into neither the {@code poi} layer nor with a
   * station-like subclass, because a stop node is not a place in its own right: the station POI is already there, and
   * duplicating it would put two entries in every list of what's nearby.
   *
   * Handled here rather than through a generated Tables row because these tags are in no OpenMapTiles mapping, and
   * adding one would mean regenerating Tables.java for a node type nothing else needs. Whether a stop node really is on
   * a line is left to the consumer, which has the line geometry to hand and can simply require the point to lie on it -
   * a check this has no cheap way to make, and which is the same check it would need anyway.
   *
   * Crossings mapped on a traffic signals node, railway crossings and kerb nodes come through here too, for the same
   * reason - see {@link #isTrafficSignalsCrossing}, {@link #isRailwayCrossing} and {@link #isKerb}.
   */
  @Override
  public void processAllOsm(SourceFeature feature, FeatureCollector features) {
    if (!feature.isPoint()) {
      return;
    }
    if (isTrafficSignalsCrossing(feature) || isRailwayCrossing(feature)) {
      Long layer = feature.getLong("layer");
      addCrossing(feature, nullIfEmpty(feature.getString("crossing")), layer == null ? 0 : layer, features);
      return;
    }
    if (isKerb(feature)) {
      addKerb(feature, features);
      return;
    }
    String subclass = stopSubclass(feature);
    if (subclass == null) {
      return;
    }
    features.point(LAYER_NAME)
      .setBufferPixels(BUFFER_SIZE)
      .putAttrs(OmtLanguageUtils.getNames(feature.tags(), translations))
      // The class the lines these nodes sit on would get from railwayClass(): heavy rail is
      // "rail", a tramway is "transit". A consumer should still key off the subclass, since
      // railway=stop turns up on tram lines too and the class then understates it.
      .setAttr(Fields.CLASS, "tram_stop".equals(subclass) ? "transit" : "rail")
      .setAttr(Fields.SUBCLASS, subclass)
      // A literal, as the transportation layer schema has no ref field of its own -
      // the same way the highway lines above carry theirs.
      .setAttr("ref", feature.getString("ref"))
      .setAttr("name", feature.getString("name"))
      // Highest zoom only
      .setMinZoom(config.maxzoom());
  }

  /**
   * The {@link Fields#SUBCLASS} to emit for a stop node, or null if this point isn't one.
   *
   * {@code railway=stop} and {@code railway=tram_stop} are the older tagging and are taken as they stand. The newer
   * {@code public_transport=stop_position} says the same thing in the scheme that replaced them, with the mode carried
   * separately - so a node is only a rail stop when it also says which mode stops there. That matters: most
   * stop_position nodes in an extract are bus stops on the road network, and taking them all would put a bus stop on
   * every line they happen to sit near.
   *
   * Both taggings are common and neither is complete. Bellgrove on the North Clyde Line carries only the newer one, so
   * before this the line had no stop of its own there and a consumer was left to guess the station from proximity. A
   * node carrying both is emitted once, since the railway tag is read first, and one carrying several modes takes the
   * heaviest.
   */
  private static String stopSubclass(SourceFeature feature) {
    // Null-checked before the lookup: Set.of() throws on contains(null), and all but a handful of
    // the points reaching here carry no railway tag at all.
    String railway = feature.getString("railway");
    if (railway != null && STOP_NODE_VALUES.contains(railway)) {
      return railway;
    }
    if (!feature.hasTag("public_transport", "stop_position")) {
      return null;
    }
    for (var mode : STOP_POSITION_MODES) {
      if (feature.hasTag(mode.getKey(), "yes")) {
        return mode.getValue();
      }
    }
    return null;
  }

  @Override
  public void process(Tables.OsmRailwayLinestring element, FeatureCollector features) {
    String railway = element.railway();
    String clazz = railwayClass(railway);
    String name = nullIfEmpty(element.name());

    if (clazz != null) {
      String service = nullIfEmpty(element.service());
      int minzoom;
      if (service != null) {
        minzoom = 14;
      } else if (FieldValues.SUBCLASS_RAIL.equals(railway)) {
        minzoom = "main".equals(element.usage()) ? 8 : 10;
      } else if (FieldValues.SUBCLASS_NARROW_GAUGE.equals(railway)) {
        minzoom = 10;
      } else if (FieldValues.SUBCLASS_LIGHT_RAIL.equals(railway)) {
        minzoom = 11;
      } else {
        minzoom = 14;
      }
      features.line(LAYER_NAME).setBufferPixels(BUFFER_SIZE)
        .setAttr(Fields.CLASS, clazz)
        .setAttr(Fields.SUBCLASS, railway)
        .setAttr(Fields.SERVICE, service(service))
        .setAttr(Fields.RAMP, element.isRamp() ? 1L : null)
        .setAttrWithMinzoom(Fields.BRUNNEL, brunnel(element.isBridge(), element.isTunnel(), element.isFord()), 10)
        .setAttrWithMinzoom(Fields.LAYER, nullIfLong(element.layer(), 0), 9)
        .setAttrWithMinzoom("name", name, config.maxzoom())
        .setAttrWithMinzoom("tunnel_name", element.source().getTag("tunnel:name"), config.maxzoom())
        .setSortKey(element.zOrder())
        .setMinPixelSize(0) // merge during post-processing, then limit by size
        .setMinZoom(minzoom);
    }
  }

  @Override
  public void process(Tables.OsmAerialwayLinestring element, FeatureCollector features) {
    features.line(LAYER_NAME).setBufferPixels(BUFFER_SIZE)
      .setAttr(Fields.CLASS, "aerialway")
      .setAttr(Fields.SUBCLASS, element.aerialway())
      .setAttr(Fields.SERVICE, service(element.service()))
      .setAttr(Fields.ONEWAY, nullIfInt(element.isOneway(), 0))
      .setAttr(Fields.RAMP, element.isRamp() ? 1L : null)
      .setAttr(Fields.BRUNNEL, brunnel(element.isBridge(), element.isTunnel(), element.isFord()))
      .setAttr(Fields.LAYER, nullIfLong(element.layer(), 0))
      .setSortKey(element.zOrder())
      .setMinPixelSize(0) // merge during post-processing, then limit by size
      .setMinZoom(12);
  }

  @Override
  public void process(Tables.OsmShipwayLinestring element, FeatureCollector features) {
    features.line(LAYER_NAME).setBufferPixels(BUFFER_SIZE)
      .setAttr(Fields.CLASS, element.shipway()) // "ferry"
      // no subclass
      .setAttr(Fields.SERVICE, service(element.service()))
      .setAttr(Fields.RAMP, element.isRamp() ? 1L : null)
      .setAttr(Fields.BRUNNEL, brunnel(element.isBridge(), element.isTunnel(), element.isFord()))
      .setAttr(Fields.LAYER, nullIfLong(element.layer(), 0))
      .setSortKey(element.zOrder())
      .setMinPixelSize(0) // merge during post-processing, then limit by size
      .setMinZoom(4)
      .setMinPixelSizeBelowZoom(10, 32); // `sql_filter: ST_Length(...)` used in OpenMapTiles translates to 32px
  }

  @Override
  public void process(Tables.OsmHighwayPolygon element, FeatureCollector features) {
    String manMade = element.manMade();
    if (isBridgeOrPier(manMade) ||
      // only allow closed ways where area=yes, and multipolygons
      // and ignore underground pedestrian areas
      (!element.source().canBeLine() && element.layer() >= 0)) {
      String highwayClass = highwayClass(element.highway(), element.publicTransport(), null, element.manMade());
      if (highwayClass != null) {
        features.polygon(LAYER_NAME).setBufferPixels(BUFFER_SIZE)
          .setAttr(Fields.CLASS, highwayClass)
          .setAttr(Fields.SUBCLASS, highwaySubclass(highwayClass, element.publicTransport(), element.highway()))
          .setAttr(Fields.BRUNNEL, brunnel("bridge".equals(manMade), false, false))
          .setAttr(Fields.LAYER, nullIfLong(element.layer(), 0))
          // A platform's number - "On platform 2" for someone who can't see the sign. Lines keep
          // their ref (see above), but a platform mapped as an area is a polygon.
          .setAttrWithMinzoom("ref", nullIfEmpty(element.source().getString("ref")), config.maxzoom())
          .setSortKey(element.zOrder())
          .setMinZoom(13);
      }
    }
  }

  @Override
  public List<VectorTile.Feature> postProcess(int zoom, List<VectorTile.Feature> items) {
    double tolerance = config.tolerance(zoom);
    double minLength = coalesce(MIN_LENGTH.apply(zoom), 0).doubleValue();
    boolean isMaxZoom = (zoom == config.maxzoom());

    // don't merge road segments with oneway tag
    // TODO merge preserving oneway instead ignoring
    int onewayId = 1;
    for (var item : items) {
      var oneway = item.tags().get(Fields.ONEWAY);
      if (oneway instanceof Number n && ONEWAY_VALUES.contains(n.intValue())) {
        item.tags().put(LIMIT_MERGE_TAG, onewayId++);
      } else if (!Objects.equals(item.tags().get(SIDEWALK_LEFT), item.tags().get(SIDEWALK_RIGHT))) {
        // Soundscape: merging can reverse a line, which would swap a road's pavements over
        item.tags().put(LIMIT_MERGE_TAG, onewayId++);
      }
      if (isMaxZoom) {
        item.tags().put(OSM_ID_MERGE_TAG, item.id());
      }
    }

    var merged = FeatureMerge.mergeLineStrings(items, minLength, tolerance, BUFFER_SIZE);

    for (var item : merged) {
      item.tags().remove(LIMIT_MERGE_TAG);
      if (isMaxZoom) {
        item.tags().remove(OSM_ID_MERGE_TAG);
      }
    }
    return merged;
  }

  enum RouteNetwork {

    US_INTERSTATE("us-interstate", null),
    US_HIGHWAY("us-highway", null),
    US_STATE("us-state", null),
    CA_TRANSCANADA("ca-transcanada", null),
    CA_PROVINCIAL_ARTERIAL("ca-provincial-arterial", null),
    CA_PROVINCIAL("ca-provincial", null),
    GB_MOTORWAY("gb-motorway", "omt-gb-motorway"),
    GB_TRUNK("gb-trunk", "omt-gb-trunk"),
    GB_PRIMARY("gb-primary", "omt-gb-primary"),
    IE_MOTORWAY("ie-motorway", "omt-ie-motorway"),
    IE_NATIONAL("ie-national", "omt-ie-national"),
    IE_REGIONAL("ie-regional", "omt-ie-regional"),
    E_ROAD("e-road", null),
    A_ROAD("a-road", null);

    final String name;
    final String network;

    RouteNetwork(String name, String network) {
      this.name = name;
      this.network = network;
    }
  }

  /** Information extracted from route relations to use when processing ways in that relation. */
  /**
   * A walking or cycling route relation - see {@link #preprocessActiveRoute}. {@code type} is the relation's route tag.
   * {@code omtRoute} is the same relation as OpenMapTiles' own {@link RouteRelation}, where it is one - see
   * {@link #preprocessOsmRelation}.
   * <p>
   * {@code networkType} is the relation's network:type. "node_network" marks one stretch of a numbered junction network
   * - the Dutch and Belgian walking and cycling networks, ref "V72-V74" between junctions V72 and V74 - which is mapped
   * as rwn/rcn like a real regional route, and which a consumer has to be able to tell apart from one.
   */
  record ActiveRoute(
    @Override long id,
    String type,
    String network,
    String networkType,
    String ref,
    String name,
    String colour,
    String osmcSymbol,
    RouteRelation omtRoute
  ) implements OsmRelationInfo {

    @Override
    public long estimateMemoryUsageBytes() {
      return CLASS_HEADER_BYTES +
        MemoryEstimator.estimateSizeLong(id) +
        POINTER_BYTES + estimateSize(type) +
        POINTER_BYTES + estimateSize(network) +
        POINTER_BYTES + estimateSize(networkType) +
        POINTER_BYTES + estimateSize(ref) +
        POINTER_BYTES + estimateSize(name) +
        POINTER_BYTES + estimateSize(colour) +
        POINTER_BYTES + estimateSize(osmcSymbol) +
        POINTER_BYTES + (omtRoute == null ? 0 : omtRoute.estimateMemoryUsageBytes());
    }
  }

  record RouteRelation(
    String ref,
    String network,
    String name,
    String colour,
    RouteNetwork networkType,
    byte rank,
    @Override long id
  ) implements OsmRelationInfo, Comparable<RouteRelation> {

    @Override
    public long estimateMemoryUsageBytes() {
      return CLASS_HEADER_BYTES +
        MemoryEstimator.estimateSize(rank) +
        POINTER_BYTES + estimateSize(ref) +
        POINTER_BYTES + estimateSize(network) +
        POINTER_BYTES + estimateSize(name) +
        POINTER_BYTES + estimateSize(colour) +
        POINTER_BYTES + // networkType
        MemoryEstimator.estimateSizeLong(id);
    }

    public int intRank() {
      return rank;
    }

    @Override
    public int compareTo(RouteRelation o) {
      return RELATION_ORDERING.compare(this, o);
    }
  }
}
