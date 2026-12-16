// The React-to-Me embeddings bundles, as a step of the Reactome release (spec 016,
// specs/016-embeddings-release-step/contracts/jenkins-job.md): the Reactome
// bundle built from the release's graph, and the User Guide bundle from the
// guide's source in the website's repository, with the chatbot's own image;
// checked with the chatbot's own reader, and each published once to the public
// embeddings location, where `./bin/embeddings_manager install` finds it.
//
// Thin, by rule: this file holds the stages and their order, credentials by id
// and what is archived. Every check and every request is
// deploy/release/embeddings.sh, which a stage only runs; it sends no mail, and
// names no host, address, account, role or path. Its parameters are a person's
// acceptance of a checked drop and the website commit to read the guide at,
// which the script reads by name. S3 is written
// with the release server's own role, so no AWS credential is named here.
// tests/deploy/test_jenkinsfile.py holds the file to this.

import org.reactome.release.jenkins.utilities.Utilities

// The release's shared library (release-jenkins-utils), as the other release
// steps use it: the release number from this job's folder, and the check that
// the graph database step succeeded.
def utils = new Utilities()

pipeline {
  agent any

  options {
    disableConcurrentBuilds()
  }

  // Empty unless a person sets them. Read by deploy/release/embeddings.sh from
  // the environment, by name (research R13): they last one run, never stored.
  parameters {
    string(name: 'ACCEPT_DROP', defaultValue: '', description: 'Collections whose drop against the previous release a person has looked at and accepts, comma-separated, or all. Empty: a drop fails the check.')
    string(name: 'ACCEPT_DROP_REASON', defaultValue: '', description: 'Why the drop is right. Required with ACCEPT_DROP; recorded in the check report with who started the run.')
    string(name: 'WEBSITE_COMMIT', defaultValue: '', description: 'The full website commit to read the User Guide at. Empty: the website main branch at the time of the run, recorded in the bundle manifest.')
  }

  stages {
    stage('Check graph step') {
      steps {
        script {
          utils.checkUpstreamBuildsSucceeded('GenerateGraphDatabase')
          env.RELEASE = utils.getReleaseVersion()
          env.STARTED_BY = currentBuild.getBuildCauses()*.shortDescription.join('; ')
        }
      }
    }

    // The image of this commit, the disk, and a bundle not yet published: each
    // stops the run before anything is paid for.
    stage('Preflight') {
      steps {
        sh 'deploy/release/embeddings.sh preflight "$RELEASE"'
      }
    }

    stage('Build') {
      steps {
        withCredentials([
          usernamePassword(credentialsId: 'neo4jUsernamePassword', usernameVariable: 'NEO4J_USERNAME', passwordVariable: 'NEO4J_PASSWORD'),
          string(credentialsId: 'openai-embeddings-api-key', variable: 'OPENAI_API_KEY')
        ]) {
          sh 'deploy/release/embeddings.sh build "$RELEASE"'
        }
      }
    }

    stage('Check') {
      steps {
        sh 'deploy/release/embeddings.sh check "$RELEASE"'
      }
    }

    // What the retrievers return from the new bundles against the previous
    // release's (research R12). For a person to read, not a gate: exit 3, large
    // changes or a previous bundle that could not be compared, marks the run
    // unstable and the bundles are still published; any other failure fails it.
    stage('Compare') {
      steps {
        withCredentials([
          string(credentialsId: 'openai-embeddings-api-key', variable: 'OPENAI_API_KEY')
        ]) {
          script {
            def status = sh(script: 'deploy/release/embeddings.sh compare "$RELEASE"', returnStatus: true)
            if (status == 3) {
              unstable('The retrieval comparison changed more than its threshold: read compare-Release*.txt.')
            } else if (status != 0) {
              error("deploy/release/embeddings.sh compare exited ${status}.")
            }
          }
        }
      }
    }

    // Checks again itself, then writes only if nothing is at the key.
    stage('Publish') {
      steps {
        sh 'deploy/release/embeddings.sh publish "$RELEASE"'
      }
    }

    // The published bundles into the chatbot running on this server, which is
    // restarted and asked that it serves them; put back if it does not. Exit 3,
    // no one chatbot here to install into or one too old to say what it serves,
    // marks the run unstable: a person reads the log.
    stage('Install') {
      steps {
        script {
          def status = sh(script: 'deploy/release/embeddings.sh install "$RELEASE"', returnStatus: true)
          if (status == 3) {
            unstable('The bundles are published; installing them needs a person: read the Install log.')
          } else if (status != 0) {
            error("deploy/release/embeddings.sh install exited ${status}.")
          }
        }
      }
    }
  }

  post {
    always {
      archiveArtifacts artifacts: 'embeddings-run/*.json, embeddings-run/*.txt, embeddings-run/**/manifest.json', allowEmptyArchive: true
    }
  }
}
